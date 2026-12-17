#!/usr/bin/env python3
"""QW4-DFP-A2: generate `crates/saber-kernels/hip/qw4_df2.hip` -- the Qwen4-35B-A3B twin of Inkling's DFlash2 drafter
glue (`ink_df2.hip`) for the incoai Qwen4 DFlash2 drafter (docs/QW4-DFLASH2.md section 4, stage A2).

The twin is the parent's TEXT with exactly these re-spellings (anchored, counted; every op and its order stays):
  * `DF_D 2304` -> 2048, `DF_G 144` -> 128 (conv groups of 16), `DF_CP 576` -> 512 (= 2 sides x 2 taps x G)
  * GQA 4 -> 8: `kvh = h >> 2` -> `h >> 3`; the context ring's row holds DF_KVH = 2 KV heads (the parent's
    literal 8 = Inkling's 8 KV heads in `((pos & 2047) * 8 + kvh)`, twice)
  * `ink_df2_cat4` -> `qw4_df2_cat5`: five tap planes (taps 19 / 23 / 27 / 31 / 35, shift 1), the fc input 5 x D
  * every symbol `ink_df2_*` -> `qw4_df2_*` (own object: `ink_df2` keeps its bytes)
plus new kernels appended: `qw4_df2_rerank16` (A2b: the head's exact rerank of the int2 screen's top 80), and `qw4_df2_mv_bf16` (f32 activations x bf16 weight rows -> f32, M rows a launch): the
drafter's unquantized projections (the conv kernel projections, the selector's hidden projection, the context K / V
the oracle reads unquantized) and the harness's bf16 head. Built -ffp-contract=off like the parent (saber-kbuild's
`qw4_df2` row).

    python3 tools/gen_qw4_df2.py          # write
    python3 tools/gen_qw4_df2.py --check  # exit 1 if the committed file differs
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
HIP = ROOT / "crates" / "saber-kernels" / "hip"
SRC = HIP / "ink_df2.hip"
OUT = HIP / "qw4_df2.hip"

MV = r'''
// ---- QW4-DFP-A2 (new): out[r][n] = sum_k x[r][k] * bf16(w[n][k]) for r < M, n < N. grid (ceil(N / 8),
// ceil(M / 8)), 256 lanes: wave w = column blockIdx.x * 8 + w, rows blockIdx.y * 8 .. + 8; lane l sums k in
// [8 l + 256 j, + 8) in order, then a 32-lane butterfly. K % 256 == 0, ldx % 4 == 0.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_mv_bf16(const float* __restrict__ x, int ldx,
                                                                  const unsigned short* __restrict__ w, int K,
                                                                  float* __restrict__ out, int ldo, int M, int N) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + wave;
  const int r0 = blockIdx.y * 8;
  if (n >= N) return;
  const int nr = min(8, M - r0);
  float acc[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) acc[r] = 0.f;
  const unsigned short* wr = w + (long)n * K;
  for (int k = lane * 8; k < K; k += 256) {
    const uint4 wv = *(const uint4*)(wr + k);
    float wf[8];
    wf[0] = __uint_as_float(wv.x << 16);
    wf[1] = __uint_as_float(wv.x & 0xffff0000u);
    wf[2] = __uint_as_float(wv.y << 16);
    wf[3] = __uint_as_float(wv.y & 0xffff0000u);
    wf[4] = __uint_as_float(wv.z << 16);
    wf[5] = __uint_as_float(wv.z & 0xffff0000u);
    wf[6] = __uint_as_float(wv.w << 16);
    wf[7] = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < nr) {
        const float4* xp = (const float4*)(x + (long)(r0 + r) * ldx + k);
        const float4 a = xp[0], b = xp[1];
        float s = acc[r];
        s = s + a.x * wf[0];
        s = s + a.y * wf[1];
        s = s + a.z * wf[2];
        s = s + a.w * wf[3];
        s = s + b.x * wf[4];
        s = s + b.y * wf[5];
        s = s + b.z * wf[6];
        s = s + b.w * wf[7];
        acc[r] = s;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const float v = df_wsum32(acc[r]);
    if (lane == 0 && r < nr) out[(long)(r0 + r) * ldo + n] = v;
  }
}
'''


RR = r'''
// ---- QW4-DFP-A2b (new): the head's EXACT rerank of the int2 screen's candidates. grid (rows), 256 lanes: row r's
// kc (<= 128) candidate token ids cand[r * kc ..] (the int2 scorer's top-kc, `dflash_head_cand_gather`) are scored
// against the bf16 head row w[id] by `qw4_df2_mv_bf16`'s own per-column arithmetic (lane l sums k in [8 l + 256 j,
// + 8) in order, a 32-lane butterfly; -ffp-contract=off) -- each score == the whole-vocab GEMV's logit bit for bit
// -- then `qw4_df2_top16`'s order (value desc, id asc) over them: cand64 [rows][16] i64 ids, unary f32. The result
// == the whole-vocab top 16 whenever the true top 16 sit inside the screen's kc.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_rerank16(const float* __restrict__ x, int ldx,
                                                                   const unsigned short* __restrict__ w, int K,
                                                                   const int* __restrict__ cid, int kc,
                                                                   long long* __restrict__ cand,
                                                                   float* __restrict__ unary) {
  __shared__ float sv[128];
  __shared__ int si[128];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x;
  const float* xr = x + (long)r * ldx;
  for (int c = wave; c < kc; c += 8) {
    const int id = cid[(long)r * kc + c];
    const unsigned short* wr = w + (long)id * K;
    float s = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
      const uint4 wv = *(const uint4*)(wr + k);
      const float4* xp = (const float4*)(xr + k);
      const float4 a = xp[0], b = xp[1];
      s = s + a.x * __uint_as_float(wv.x << 16);
      s = s + a.y * __uint_as_float(wv.x & 0xffff0000u);
      s = s + a.z * __uint_as_float(wv.y << 16);
      s = s + a.w * __uint_as_float(wv.y & 0xffff0000u);
      s = s + b.x * __uint_as_float(wv.z << 16);
      s = s + b.y * __uint_as_float(wv.z & 0xffff0000u);
      s = s + b.z * __uint_as_float(wv.w << 16);
      s = s + b.w * __uint_as_float(wv.w & 0xffff0000u);
    }
    const float v = df_wsum32(s);
    if (lane == 0) {
      sv[c] = v;
      si[c] = id;
    }
  }
  __syncthreads();
  if (wave != 0) return;
  for (int round = 0; round < 16; ++round) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bs = -1;
    for (int c = lane; c < kc; c += 32)
      if (si[c] != 0x7fffffff && df_better(sv[c], si[c], bv, bi)) {
        bv = sv[c];
        bi = si[c];
        bs = c;
      }
    float cv = bv;
    int ci = bi;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(cv, o, 32);
      const int oi = __shfl_xor(ci, o, 32);
      if (df_better(ov, oi, cv, ci)) {
        cv = ov;
        ci = oi;
      }
    }
    if (bs >= 0 && bi == ci) si[bs] = 0x7fffffff;
    if (lane == 0) {
      cand[(long)r * 16 + round] = (long long)(unsigned)ci;
      unary[(long)r * 16 + round] = cv;
    }
  }
}
'''


AT = r'''
// ---- QW4-DFP-A2b (new): `qw4_df2_attn`'s twin with vector loads (the same keys, mask, softmax and arguments; f32
// sums in another order): QK = one key a lane, q from LDS and the key as float4; PV = 8 key slices of float4
// lanes (lane = 4 dims) then an LDS sum over the slices -- A2's PV walked S / 2 keys serially per lane.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_attn4(
    const float* __restrict__ q, int ldq, const float* __restrict__ kr, const float* __restrict__ vr,
    long sstride, const float* __restrict__ bk, const float* __restrict__ bv, int ldb,
    const int* __restrict__ ppos, const int* __restrict__ slots, float* __restrict__ o, int ldo,
    float scale) {
  __shared__ float4 qs[DF_HD / 4];
  __shared__ float sc[DF_MAXS];
  __shared__ float red[8];
  __shared__ float4 acc8[8][DF_HD / 4];
  const int row = blockIdx.x, h = blockIdx.y, kvh = h >> 3, tid = threadIdx.x;
  const int sq = row >> 3, t = row & 7;
  const int p = ppos[sq];
  const long sb = (long)(slots ? slots[sq] : 0) * sstride;
  const int i = p + t;
  const int lo = max(0, i - (DF_W - 1));
  const int nctx = p - lo, S = nctx + 8;
  const float* bkr = bk + (long)(sq * 8) * ldb + kvh * DF_HD;
  const float* bvr = bv + (long)(sq * 8) * ldb + kvh * DF_HD;
  if (tid < DF_HD / 4) qs[tid] = ((const float4*)(q + (long)row * ldq + h * DF_HD))[tid];
  __syncthreads();
  float mx = -INFINITY;
  for (int j = tid; j < S; j += 256) {
    const float4* k = (const float4*)(j < nctx ? kr + sb + ((long)((lo + j) & (DF_W - 1)) * DF_KVH + kvh) * DF_HD
                                               : bkr + (long)(j - nctx) * ldb);
    float d0 = 0.f, d1 = 0.f;
#pragma unroll 8
    for (int e = 0; e < DF_HD / 4; e += 2) {
      const float4 a = k[e], b = k[e + 1], qa = qs[e], qb = qs[e + 1];
      d0 = d0 + qa.x * a.x + qa.y * a.y + qa.z * a.z + qa.w * a.w;
      d1 = d1 + qb.x * b.x + qb.y * b.y + qb.z * b.z + qb.w * b.w;
    }
    const float d = (d0 + d1) * scale;
    sc[j] = d;
    mx = fmaxf(mx, d);
  }
  mx = df_bmax256(mx, red);
  float sum = 0.f;
  for (int j = tid; j < S; j += 256) {
    const float e = expf(sc[j] - mx);
    sc[j] = e;
    sum = sum + e;
  }
  sum = df_bsum256(sum, red);
  __syncthreads();
  const int d4 = tid & 31, part = tid >> 5;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int j = part; j < S; j += 8) {
    const float4 v = ((const float4*)(j < nctx ? vr + sb + ((long)((lo + j) & (DF_W - 1)) * DF_KVH + kvh) * DF_HD
                                               : bvr + (long)(j - nctx) * ldb))[d4];
    const float w = sc[j];
    a.x = a.x + w * v.x;
    a.y = a.y + w * v.y;
    a.z = a.z + w * v.z;
    a.w = a.w + w * v.w;
  }
  acc8[part][d4] = a;
  __syncthreads();
  if (tid < DF_HD) {
    const float* f = (const float*)acc8;
    float r = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) r = r + f[s * DF_HD + tid];
    o[(long)row * ldo + h * DF_HD + tid] = r / sum;
  }
}
'''


KS = r'''
// ---- QW4-DFP-A2b (new): `qw4_df2_mv_bf16` with K split 4 ways (the drafter's small-N projections: kernel
// projections N 512, the selector's N 256 -- A2's one-wave-a-column form put 64 workgroups on the card). grid
// (ceil(N / 2), ceil(M / 8)), 256 lanes: wave w = column blockIdx.x * 2 + (w >> 2), K quarter (w & 3); an LDS
// sum of the quarters. K % 1024 == 0.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_mv_ks(const float* __restrict__ x, int ldx,
                                                                const unsigned short* __restrict__ w, int K,
                                                                float* __restrict__ out, int ldo, int M, int N) {
  __shared__ float red[8][8];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * 2 + (wave >> 2), ks = wave & 3;
  const int r0 = blockIdx.y * 8;
  const int nr = min(8, M - r0);
  float acc[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) acc[r] = 0.f;
  if (n < N) {
    const unsigned short* wr = w + (long)n * K;
    const int k1 = (ks + 1) * (K >> 2);
    for (int k = ks * (K >> 2) + lane * 8; k < k1; k += 256) {
      const uint4 wv = *(const uint4*)(wr + k);
      float wf[8];
      wf[0] = __uint_as_float(wv.x << 16);
      wf[1] = __uint_as_float(wv.x & 0xffff0000u);
      wf[2] = __uint_as_float(wv.y << 16);
      wf[3] = __uint_as_float(wv.y & 0xffff0000u);
      wf[4] = __uint_as_float(wv.z << 16);
      wf[5] = __uint_as_float(wv.z & 0xffff0000u);
      wf[6] = __uint_as_float(wv.w << 16);
      wf[7] = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r < nr) {
          const float4* xp = (const float4*)(x + (long)(r0 + r) * ldx + k);
          const float4 a = xp[0], b = xp[1];
          float s = acc[r];
          s = s + a.x * wf[0];
          s = s + a.y * wf[1];
          s = s + a.z * wf[2];
          s = s + a.w * wf[3];
          s = s + b.x * wf[4];
          s = s + b.y * wf[5];
          s = s + b.z * wf[6];
          s = s + b.w * wf[7];
          acc[r] = s;
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const float v = df_wsum32(acc[r]);
    if (lane == 0) red[wave][r] = v;
  }
  __syncthreads();
  if (threadIdx.x < 16) {
    const int c = threadIdx.x >> 3, r = threadIdx.x & 7, nn = blockIdx.x * 2 + c;
    if (nn < N && r < nr)
      out[(long)(r0 + r) * ldo + nn] = ((red[c * 4][r] + red[c * 4 + 1][r]) + red[c * 4 + 2][r]) + red[c * 4 + 3][r];
  }
}
'''


def sub(text, old, new, n=1):
    c = text.count(old)
    assert c == n, f"anchor occurs {c} times (want {n}): {old[:80]!r}"
    return text.replace(old, new)


BK = r'''
// ---- QW4-DFP-A2c (new): the W8 screen's block maxima. grid (nblk, rows), 32 lanes: row r's 64 logits [64 b, + 64) of
// lg (f32, row stride ld, n live columns) -> their top kc (<= 64; A2c: 16, so no 64-column block can hide a
// member of the row's top 16 -- at 8, the digit tokens 11..25 of block 0 overflowed it) by `df_better` (value desc, id asc), the layout of the int2
// scorer's emit (`dflash_draft_head_int2_*_lx_topk`): bmax / bidx [rows][nblk * kc], so `dflash_topk_f32_*_k80` +
// `dflash_head_cand_gather` select the screen's top 80 as on the int2 route.
extern "C" __global__ __launch_bounds__(32) void qw4_df2_blk8(const float* __restrict__ lg, int ld, int n, int nblk,
                                                              float* __restrict__ bmax, int* __restrict__ bidx, int kc) {
  const int b = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
  const float* x = lg + (long)r * ld;
  int i0 = b * 64 + lane, i1 = i0 + 32;
  float v0 = i0 < n ? x[i0] : -INFINITY, v1 = i1 < n ? x[i1] : -INFINITY;
  if (i0 >= n) i0 = 0x7fffffff;
  if (i1 >= n) i1 = 0x7fffffff;
  const long o = (long)r * nblk * kc + (long)b * kc;
  for (int c = 0; c < kc; ++c) {
    float bv = v0;
    int bi = i0;
    if (df_better(v1, i1, bv, bi)) {
      bv = v1;
      bi = i1;
    }
    for (int s = 16; s > 0; s >>= 1) {
      const float ov = __shfl_xor(bv, s, 32);
      const int oi = __shfl_xor(bi, s, 32);
      if (df_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      bmax[o + c] = bv;
      bidx[o + c] = bi;
    }
    if (bi == i0) {
      v0 = -INFINITY;
      i0 = 0x7fffffff;
    } else if (bi == i1) {
      v1 = -INFINITY;
      i1 = 0x7fffffff;
    }
  }
}
// ---- QW4-DFP-A2c (new): `dflash_topk_f32_gather_k80` at k <= 128 (the W8 screen's width; the threshold pass
// `dflash_topk_f32_thresh_k80` is k-generic): every element whose composite key (mono(value) << 32 | ~index) is at
// least thresh[row], ranked descending. grid (rows), 1024 lanes; vals / idx [rows][k].
extern "C" __global__ __launch_bounds__(1024) void qw4_df2_gather128(const float* __restrict__ x,
                                                                     const unsigned long long* __restrict__ thresh,
                                                                     float* __restrict__ vals, int* __restrict__ idx,
                                                                     int rows, int n, int k) {
  const int row = (int)blockIdx.x;
  if (row >= rows || k <= 0 || k > 128) return;
  const int tid = (int)threadIdx.x;
  __shared__ unsigned long long sel[128];
  __shared__ int nsel;
  if (tid == 0) nsel = 0;
  __syncthreads();
  const unsigned long long th = thresh[row];
  const float* xr = x + (long)row * n;
  for (int e = tid; e < n; e += 1024) {
    const unsigned b = __float_as_uint(xr[e]);
    const unsigned mono = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    const unsigned long long key = ((unsigned long long)mono << 32) | (unsigned)(~(unsigned)e);
    if (key >= th) {
      const int p = atomicAdd(&nsel, 1);
      if (p < 128) sel[p] = key;
    }
  }
  __syncthreads();
  const int m = nsel < k ? nsel : k;
  if (tid < m) {
    const unsigned long long mine = sel[tid];
    int rank = 0;
    for (int j = 0; j < m; ++j) rank += (sel[j] > mine) ? 1 : 0;
    const int e = (int)(~(unsigned)(mine & 0xffffffffu));
    vals[(long)row * k + rank] = xr[e];
    idx[(long)row * k + rank] = e;
  }
}
'''

CB = r'''
// ---- QW4-DFP-A4 (new): `qw4_df2_cat5` straight from the engine's bf16 tap buffer (`Df2Rank::tap`, [5][rows][D]
// bf16): out[r] = f32([taps0[row0 + r] ; ... ; taps4[row0 + r]]) -- the host bf16 -> f32 stage of A3 on the card
// (bf16 -> f32 is exact). grid (rows, 5 * D / 256)
extern "C" __global__ __launch_bounds__(256) void qw4_df2_cat5h(const unsigned short* __restrict__ taps, long plane,
                                                                int row0, float* __restrict__ out) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * 256 + threadIdx.x;  // 0 .. 5D
  const int q = c / DF_D, h = c - q * DF_D;
  out[(long)r * 5 * DF_D + c] = __uint_as_float((unsigned)taps[q * plane + (long)(row0 + r) * DF_D + h] << 16);
}
// ---- QW4-DF2-P1 (new): compacted `qw4_df2_cat5h` for graph-captured `store_batch`: row r reads
// tap row `arow[r]` if `aslot[r] >= 0`, else 0.0f (pad rows of a bucketed append graph).
// grid (rows, 5 * D / 256), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_cat5h_c(const unsigned short* __restrict__ taps, long plane,
                                                                  const int* __restrict__ arow,
                                                                  const int* __restrict__ aslot,
                                                                  float* __restrict__ out) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * 256 + threadIdx.x;  // 0 .. 5D
  const int q = c / DF_D, h = c - q * DF_D;
  const int sl = aslot[r];
  out[(long)r * 5 * DF_D + c] =
      sl >= 0 ? __uint_as_float((unsigned)taps[q * plane + (long)arow[r] * DF_D + h] << 16) : 0.f;
}
// ---- QW4-DF2-P1 (new): fill block residual `hres` [nseq * 8][D] f32 from `anch` [nseq][D] bf16
// (row 0 of each 8-row block) and the resident `mask` [D] f32 (rows 1..7). Removes per-step CPU
// bf16->f32 conversion and 7x redundant mask_row H2D copies. grid (nseq * 8, D / 256), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_emb_fill(const unsigned short* __restrict__ anch,
                                                                   const float* __restrict__ mask,
                                                                   float* __restrict__ hres) {
  const int r = blockIdx.x;
  const int h = blockIdx.y * 256 + threadIdx.x;
  const int sq = r >> 3, t = r & 7;
  hres[(long)r * DF_D + h] =
      t == 0 ? __uint_as_float((unsigned)anch[(long)sq * DF_D + h] << 16) : mask[h];
}
'''

KVBF = r'''
// ---- QW4-DF2-P2 (new): `qw4_df2_ring` storing bf16 (round-to-nearest-even, same law as
// `qw4_df2_f2bf`) into a bf16 context ring (halves DF2 KV VRAM, attention bandwidth, and pcache
// snapshot bytes). sstride is in u16 elements (= cstride / 2).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_ring_bf16(
    const float* __restrict__ src, int ld, unsigned short* __restrict__ ring, long sstride, int n,
    const int* __restrict__ ppos, int div, int add, const int* __restrict__ slots) {
  const int r = blockIdx.x;
  const int slot = slots ? slots[r] : 0;
  if (slot < 0) return;
  const int pos = ppos[r / div] + r % div + add;
  const int c = blockIdx.y * 256 + threadIdx.x;
  if (c >= n) return;
  const unsigned u = __float_as_uint(src[(long)r * ld + c]);
  ring[slot * sstride + (long)(pos & (DF_W - 1)) * n + c] =
      (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// ---- QW4-DF2-P2 (new): `qw4_df2_attn4` reading a bf16 context ring (`kr`, `vr`, sstride in u16
// elements = cstride / 2; block keys `bk`, `bv` stay f32). 128-bit `uint4` loads in QK and 64-bit
// `uint2` loads in PV halve context KV traffic.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_attn4_bf16(
    const float* __restrict__ q, int ldq, const unsigned short* __restrict__ kr,
    const unsigned short* __restrict__ vr, long sstride, const float* __restrict__ bk,
    const float* __restrict__ bv, int ldb, const int* __restrict__ ppos,
    const int* __restrict__ slots, float* __restrict__ o, int ldo, float scale) {
  __shared__ float4 qs[DF_HD / 4];
  __shared__ float sc[DF_MAXS];
  __shared__ float red[8];
  __shared__ float4 acc8[8][DF_HD / 4];
  const int row = blockIdx.x, h = blockIdx.y, kvh = h >> 3, tid = threadIdx.x;
  const int sq = row >> 3, t = row & 7;
  const int p = ppos[sq];
  const long sb = (long)(slots ? slots[sq] : 0) * sstride;
  const int i = p + t;
  const int lo = max(0, i - (DF_W - 1));
  const int nctx = p - lo, S = nctx + 8;
  const float* bkr = bk + (long)(sq * 8) * ldb + kvh * DF_HD;
  const float* bvr = bv + (long)(sq * 8) * ldb + kvh * DF_HD;
  if (tid < DF_HD / 4) qs[tid] = ((const float4*)(q + (long)row * ldq + h * DF_HD))[tid];
  __syncthreads();
  float mx = -INFINITY;
  for (int j = tid; j < S; j += 256) {
    float d0 = 0.f, d1 = 0.f;
    if (j < nctx) {
      const uint4* k8 =
          (const uint4*)(kr + sb + ((long)((lo + j) & (DF_W - 1)) * DF_KVH + kvh) * DF_HD);
#pragma unroll 8
      for (int e = 0; e < DF_HD / 8; ++e) {
        const uint4 w = k8[e];
        const float4 qa = qs[2 * e], qb = qs[2 * e + 1];
        d0 = d0 + qa.x * __uint_as_float(w.x << 16) + qa.y * __uint_as_float(w.x & 0xffff0000u) +
             qa.z * __uint_as_float(w.y << 16) + qa.w * __uint_as_float(w.y & 0xffff0000u);
        d1 = d1 + qb.x * __uint_as_float(w.z << 16) + qb.y * __uint_as_float(w.z & 0xffff0000u) +
             qb.z * __uint_as_float(w.w << 16) + qb.w * __uint_as_float(w.w & 0xffff0000u);
      }
    } else {
      const float4* k = (const float4*)(bkr + (long)(j - nctx) * ldb);
#pragma unroll 8
      for (int e = 0; e < DF_HD / 4; e += 2) {
        const float4 a = k[e], b = k[e + 1], qa = qs[e], qb = qs[e + 1];
        d0 = d0 + qa.x * a.x + qa.y * a.y + qa.z * a.z + qa.w * a.w;
        d1 = d1 + qb.x * b.x + qb.y * b.y + qb.z * b.z + qb.w * b.w;
      }
    }
    const float d = (d0 + d1) * scale;
    sc[j] = d;
    mx = fmaxf(mx, d);
  }
  mx = df_bmax256(mx, red);
  float sum = 0.f;
  for (int j = tid; j < S; j += 256) {
    const float e = expf(sc[j] - mx);
    sc[j] = e;
    sum = sum + e;
  }
  sum = df_bsum256(sum, red);
  __syncthreads();
  const int d4 = tid & 31, part = tid >> 5;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int j = part; j < S; j += 8) {
    float4 v;
    if (j < nctx) {
      const uint2 u =
          ((const uint2*)(vr + sb + ((long)((lo + j) & (DF_W - 1)) * DF_KVH + kvh) * DF_HD))[d4];
      v = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                      __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    } else {
      v = ((const float4*)(bvr + (long)(j - nctx) * ldb))[d4];
    }
    const float w = sc[j];
    a.x = a.x + w * v.x;
    a.y = a.y + w * v.y;
    a.z = a.z + w * v.z;
    a.w = a.w + w * v.w;
  }
  acc8[part][d4] = a;
  __syncthreads();
  if (tid < DF_HD) {
    const float* f = (const float*)acc8;
    float r = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) r = r + f[s * DF_HD + tid];
    o[(long)row * ldo + h * DF_HD + tid] = r / sum;
  }
}
'''


def gen():
    t = SRC.read_text()
    t = sub(t, "#define DF_D 2304\n", "#define DF_D 2048\n")
    t = sub(t, "#define DF_G 144\n", "#define DF_G 128\n")
    t = sub(t, "#define DF_CP 576\n", "#define DF_CP 512\n#define DF_KVH 2  // QW4-DFP-A2: KV heads (the ring row)\n")
    t = sub(t, "kvh = h >> 2,", "kvh = h >> 3,")
    t = sub(t, "((long)((lo + j) & (DF_W - 1)) * 8 + kvh)", "((long)((lo + j) & (DF_W - 1)) * DF_KVH + kvh)", 2)
    # the fc input: five tap planes
    t = sub(t, "// grid (rows, 4 * D / 256)\n", "// grid (rows, 5 * D / 256)\n")
    t = sub(t, "void ink_df2_cat4(", "void qw4_df2_cat5(")
    t = sub(t, "const int c = blockIdx.y * 256 + threadIdx.x;  // 0 .. 4D\n",
            "const int c = blockIdx.y * 256 + threadIdx.x;  // 0 .. 5D\n")
    t = sub(t, "out[(long)r * 4 * DF_D + c]", "out[(long)r * 5 * DF_D + c]")
    n = t.count("void ink_df2_")
    assert n == 11, n  # cat5 renamed above; rms hnr ring conv attn rows top16 f2bf pick walk i8_w8
    t = t.replace("void ink_df2_", "void qw4_df2_")
    head = ("// GENERATED by tools/gen_qw4_df2.py -- do not edit by hand, re-run the generator.\n"
            "// QW4-DFP-A2: Inkling's DFlash2 drafter glue (`ink_df2.hip`) at the incoai Qwen4 drafter's geometry\n"
            "// (D 2,048, 128 conv groups, 16 q / 2 KV heads = GQA 8, five taps), verbatim except the re-spellings the\n"
            "// generator lists, + `qw4_df2_mv_bf16` / `qw4_df2_rerank16` / `qw4_df2_attn4` / `qw4_df2_mv_ks` / `qw4_df2_blk8` / `qw4_df2_gather128` / `qw4_df2_cat5h` (new). The parent's header comment follows unchanged.\n")
    # QW4-DFP-B2 (new): `qw4_df2_i8_w8m` = `qw4_df2_i8_w8` verbatim with the grid swapped -- grid (M / 16,
    # N / 16): the m-tiles of one n-tile are dispatched adjacently, so a batched round (64 rows = 4 m-tiles)
    # reads each weight tile from DRAM once and the other m-tiles hit L2. Same math, byte-exact.
    k0 = t.index('extern "C" __global__ __launch_bounds__(512) void qw4_df2_i8_w8(')
    k1 = t.index("\n}\n", k0) + 3
    w8m = t[k0:k1]
    w8m = sub(w8m, "void qw4_df2_i8_w8(", "void qw4_df2_i8_w8m(")
    w8m = sub(w8m, "const int mt = blockIdx.y, n0 = blockIdx.x * 16;", "const int mt = blockIdx.x, n0 = blockIdx.y * 16;")
    w8m = "\n// ---- QW4-DFP-B2 (new): qw4_df2_i8_w8 with grid (M / 16, N / 16) -- m-tiles adjacent (L2 reuse of W).\n" + w8m
    return head + t.rstrip() + "\n" + MV + RR + AT + KS + BK + CB + w8m + KVBF


def main():
    txt = gen()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != txt:
            print("DIFFERS: qw4_df2.hip")
            sys.exit(1)
        print("qw4_df2.hip == generator")
        return
    OUT.write_text(txt)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(txt)} B)")


if __name__ == "__main__":
    main()
