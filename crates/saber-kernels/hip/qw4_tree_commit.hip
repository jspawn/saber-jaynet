// QW4-W4: Qwen4-35B-A3B tree-verify glue & eager commit-compaction kernels (built -ffp-contract=off).
//   qw4_tree_kv_compact                         ordered KV + inline INT8 scale compaction across all QSA layers
//   qw4_gdn_tree16_advance_layers_f16s_k128_v128 multi-layer GDN tree16 state advance (all 30 layers in 1 launch)
//   qw4_ple_conv_tree_h2048                     Layer-1 PLE dilated conv over tree ancestor source table
//   qw4_ple_conv_tree_commit_h2048              Layer-1 PLE conv history compaction to canonical chain state
//   qw4_tree_qsa_commit                         QSA indexer ring + compressed-key update along accepted tree path
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "sgdn_tree.h"

namespace qw4_tc {

typedef unsigned int u32;
union G8 { uint4 u4; __bf16 h[8]; };
union G4 { uint2 u2; __bf16 h[4]; };

constexpr int FG_W = 8192;
constexpr float FG_EPS = 1e-6f;

__device__ __forceinline__ float bf(float x) { return (float)(__bf16)x; }
__device__ __forceinline__ float rsqrt_exact(float v) { return (float)(1.0 / sqrt((double)v)); }
__device__ __forceinline__ float bfmul(float a, float b) {
  return __builtin_bit_cast(float, __builtin_bit_cast(unsigned, a * b) & 0xffff0000u);
}

__device__ __forceinline__ float fn_hexp(float t) {
  t = fminf(fmaxf(t, -80.f), 80.f);
  const float kn = rintf(t * (float)1.4426950408889634);
  float r = t - kn * (float)0.693145751953125;
  r = r - kn * (float)1.4286068203094173e-06;
  float p = (float)(1.0 / 5040);
  p = p * r + (float)(1.0 / 720);
  p = p * r + (float)(1.0 / 120);
  p = p * r + (float)(1.0 / 24);
  p = p * r + (float)(1.0 / 6);
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  return ldexpf(p, (int)kn);
}
__device__ __forceinline__ float fn_silu(float v) { return v * (1.f / (1.f + fn_hexp(-v))); }

__device__ __forceinline__ void fg_ld8(const __bf16 *p, float out[8]) {
  G8 v;
  v.u4 = *(const uint4 *)p;
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = (float)v.h[i];
}
__device__ __forceinline__ void fg_st8(__bf16 *p, const float x[8]) {
  G8 v;
#pragma unroll
  for (int i = 0; i < 8; ++i) v.h[i] = (__bf16)x[i];
  *(uint4 *)p = v.u4;
}

__device__ __forceinline__ void fg_norm_rope128(float x[4], const __bf16 *__restrict__ w,
                                                const __bf16 *__restrict__ cos_sin,
                                                const long p3[3], int lane, int sec_h,
                                                int sec_w) {
  float a0 = x[0] * x[0], a1 = x[1] * x[1], a2 = x[2] * x[2], a3 = x[3] * x[3];
  float sum = ((a0 + a1) + a2) + a3;
  for (int o = 1; o < 32; o <<= 1) sum += __shfl_down(sum, o);
  float inv = 0.f;
  if (lane == 0) inv = rsqrt_exact(__shfl(sum, 0) / 128.f + FG_EPS);
  inv = __shfl(inv, 0);
  float n[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) n[j] = bf((x[j] * inv) * ((float)w[4 * lane + j] + 1.f));
  float other[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) other[j] = __shfl_xor(n[j], 8);
  if (lane < 16) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = (lane & 7) * 4 + j;
      const int r = i % 3;
      const int sec = (r == 1 && i <= 3 * sec_h) ? 1 : ((r == 2 && i <= 3 * sec_w) ? 2 : 0);
      const long p = p3[sec];
      const float c = (float)cos_sin[p * 64 + i];
      const float sn = (float)cos_sin[p * 64 + 32 + i];
      const float t = bfmul(other[j], sn);
      n[j] = bfmul(n[j], c) + (lane < 8 ? -t : t);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] = n[j];
}

}  // namespace qw4_tc

// 1. Ordered KV + inline INT8 scale compaction across all QSA layers and KV heads.
// grid (n_qsa_layers, n_kv_heads, 1), block 64.
// `moves` is `[n_qsa_layers][n_moves][2]` i32 `(src_slot, dst_slot)` per layer (supports tiered KV
// where each QSA layer has its own page table).
extern "C" __global__ __launch_bounds__(64) void qw4_tree_kv_compact(
    const unsigned long long *__restrict__ layer_base, const int *__restrict__ moves, int n_moves,
    long block_stride, long head_stride, int row_bytes, int block_size, int is_i8) {
  const int layer = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
  unsigned char *base = (unsigned char *)layer_base[layer] + (size_t)head * head_stride;
  const int *lm = moves + (size_t)layer * (size_t)n_moves * 2;
  for (int m = 0; m < n_moves; ++m) {
    const int s = lm[2 * m], d = lm[2 * m + 1];
    const size_t sb = (size_t)(s / block_size), so = (size_t)(s % block_size);
    const size_t db = (size_t)(d / block_size), doff = (size_t)(d % block_size);
    unsigned char *spage = base + sb * block_stride;
    unsigned char *dpage = base + db * block_stride;
    const unsigned char *src = spage + so * row_bytes;
    unsigned char *dst = dpage + doff * row_bytes;
    for (int i = tid * 16; i < row_bytes; i += 64 * 16)
      *(uint4 *)(dst + i) = *(const uint4 *)(src + i);
    if (is_i8 && tid == 0) {
      *(uint2 *)(dpage + 8192 + doff * 8) = *(const uint2 *)(spage + 8192 + so * 8);
      *(uint2 *)(dpage + 8320 + doff * 8) = *(const uint2 *)(spage + 8320 + so * 8);
    }
    __syncthreads();
  }
}

// 2. Multi-layer GDN tree16 advance (all 30 GDN layers x 16 V-heads in ONE launch).
// grid (n_gdn_layers, H, nseq), block 256.
extern "C" __global__ __launch_bounds__(256) void qw4_gdn_tree16_advance_layers_f16s_k128_v128(
    const unsigned long long *__restrict__ state_base,
    const unsigned long long *__restrict__ ts_base, long st_slot, long st_head,
    const int *__restrict__ slot, const int *__restrict__ slot_out, long ts_seq, long ts_head,
    const int *__restrict__ acc) {
  sgdn::u16 *state = (sgdn::u16 *)state_base[blockIdx.x];
  const float *ts = (const float *)ts_base[blockIdx.x];
  sgdn::tree_advance_kernel<16>(state, st_slot, st_head, slot, slot_out, ts, ts_seq, ts_head, acc,
                                blockIdx.z, blockIdx.y);
}

// 3a. Layer-1 PLE dilated conv over tree ancestor source table `ple_src[W * 4]`.
// grid (W, 4, 1), block 256. Does NOT mutate `st_in`; saves `xc[t]` into `tree_xc[t]`.
extern "C" __global__ __launch_bounds__(256) void qw4_ple_conv_tree_h2048(
    const __bf16 *__restrict__ xc, const __bf16 *__restrict__ gv, const __bf16 *__restrict__ xs,
    const __bf16 *__restrict__ cw, const __bf16 *__restrict__ st_in, __bf16 *__restrict__ tree_xc,
    const int *__restrict__ ple_src, int slot, int hist, __bf16 *__restrict__ out,
    __bf16 *__restrict__ ple) {
  const int t = blockIdx.x;
  const int ch = ((int)blockIdx.y * 256 + (int)threadIdx.x) * 8;
  const long sbase = (long)slot * hist * qw4_tc::FG_W;
  float x[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int id = ple_src[t * 4 + j];
    if (id >= 0) {
      qw4_tc::fg_ld8(xc + (long)id * qw4_tc::FG_W + ch, x[j]);
    } else if (id > -999) {
      qw4_tc::fg_ld8(st_in + sbase + (long)(-1 - id) * qw4_tc::FG_W + ch, x[j]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) x[j][e] = 0.f;
    }
  }
  float w[8][4];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    qw4_tc::G4 v;
    v.u2 = *(const uint2 *)(cw + (long)(ch + e) * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) w[e][j] = (float)v.h[j];
  }
  float g[8], xv[8], o[8], p[8];
  qw4_tc::fg_ld8(gv + (long)t * qw4_tc::FG_W + ch, g);
  qw4_tc::fg_ld8(xs + (long)t * qw4_tc::FG_W + ch, xv);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float a = w[e][0] * x[0][e];
    a = a + w[e][1] * x[1][e];
    a = a + w[e][2] * x[2][e];
    a = a + w[e][3] * x[3][e];
    const float c = qw4_tc::bf(a);
    p[e] = qw4_tc::bf(g[e] + qw4_tc::bf(qw4_tc::fn_silu(c)));
    o[e] = qw4_tc::bf(xv[e] + p[e]);
  }
  qw4_tc::fg_st8(out + (long)t * qw4_tc::FG_W + ch, o);
  if (ple != nullptr) qw4_tc::fg_st8(ple + (long)t * qw4_tc::FG_W + ch, p);
  *(uint4 *)(tree_xc + (long)t * qw4_tc::FG_W + ch) =
      *(const uint4 *)(xc + (long)t * qw4_tc::FG_W + ch);
}

// 3b. Layer-1 PLE conv history commit into canonical `st_out` (`drop = 0`).
// grid (hist, 4, 1), block 256.
extern "C" __global__ __launch_bounds__(256) void qw4_ple_conv_tree_commit_h2048(
    const __bf16 *__restrict__ tree_xc, const __bf16 *__restrict__ st_in,
    __bf16 *__restrict__ st_out, const int *__restrict__ commit_src, int slot, int hist) {
  const int ro = blockIdx.x;
  const int ch = ((int)blockIdx.y * 256 + (int)threadIdx.x) * 8;
  const long sbase = (long)slot * hist * qw4_tc::FG_W;
  const int id = commit_src[ro];
  uint4 val;
  if (id >= 0) {
    val = *(const uint4 *)(tree_xc + (long)id * qw4_tc::FG_W + ch);
  } else if (id > -999) {
    val = *(const uint4 *)(st_in + sbase + (long)(-1 - id) * qw4_tc::FG_W + ch);
  } else {
    val = make_uint4(0u, 0u, 0u, 0u);
  }
  *(uint4 *)(st_out + sbase + (long)ro * qw4_tc::FG_W + ch) = val;
}

// 4. QSA indexer ring + compressed-key commit along accepted tree path (all QSA layers in 1 launch).
// grid (n_qsa_layers, 1, 1), block 32 (one wave per QSA layer).
extern "C" __global__ __launch_bounds__(32) void qw4_tree_qsa_commit(
    const unsigned long long *__restrict__ tree_ikey_base,
    const unsigned long long *__restrict__ ring_base,
    const unsigned long long *__restrict__ ringp_base,
    const unsigned long long *__restrict__ comp_base,
    const unsigned long long *__restrict__ kw_base, const __bf16 *__restrict__ cos_sin,
    const int *__restrict__ block_table, int max_blocks, int slot, int ring_rows, long pos0,
    const int *__restrict__ path_rows, int n_acc, int sec_h, int sec_w) {
  const int ql = blockIdx.x, lane = threadIdx.x;
  const __bf16 *tikey = (const __bf16 *)tree_ikey_base[ql];
  __bf16 *ring = (__bf16 *)ring_base[ql];
  long *ringp = (long *)ringp_base[ql];
  __bf16 *comp = (__bf16 *)comp_base[ql];
  const __bf16 *kw = (const __bf16 *)kw_base[ql];
  const long rbase = (long)slot * ring_rows;
  for (int d = 0; d < n_acc; ++d) {
    const int r = path_rows[d];
    const long lp = pos0 + d;
    const long rslot = rbase + (lp % ring_rows);
    *(uint2 *)(ring + rslot * 128 + 4 * lane) = *(const uint2 *)(tikey + (long)r * 128 + 4 * lane);
    if (lane < 3) ringp[rslot * 3 + lane] = lp;
    if (lp >= 3 && ((lp + 1) & 3) == 0) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      for (int j = 0; j < 4; ++j) {
        const long pj = lp - 3 + j;
        const long rs = rbase + (pj % ring_rows);
        qw4_tc::G4 v;
        v.u2 = *(const uint2 *)(ring + rs * 128 + 4 * lane);
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = acc[e] + (float)v.h[e];
      }
      float x[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) x[e] = qw4_tc::bf(acc[e] * 0.25f);
      const long rs0 = rbase + ((lp - 3) % ring_rows);
      const long p3[3] = {ringp[rs0 * 3], ringp[rs0 * 3 + 1], ringp[rs0 * 3 + 2]};
      qw4_tc::fg_norm_rope128(x, kw, cos_sin, p3, lane, sec_h, sec_w);
      const long g = lp >> 2;
      const long page = max_blocks > 0 ? block_table[(long)slot * max_blocks + (g >> 2)]
                                       : block_table[(g >> 2) - (pos0 >> 4)];
      qw4_tc::G4 o;
#pragma unroll
      for (int e = 0; e < 4; ++e) o.h[e] = (__bf16)x[e];
      *(uint2 *)(comp + (page * 4 + (g & 3)) * 128 + 4 * lane) = o.u2;
    }
  }
}

// 5. Parallel-row tree GDN conv (ROWS_PAR = 4 waves per unit -> grid (1, 2*Hg+H, 1) = 32 WGs,
// 8x higher CU utilization and 4x shorter serial depth than p27_gdn_conv_tree_w4_h128_hpb8).
extern "C" __global__ __launch_bounds__(128) void qw4_gdn_conv_tree_w4_h128_p4(
    sgdn::cbf x, long xpitch, sgdn::cbf wgt, sgdn::cbf bias, sgdn::wbf cstate, long cs_seq,
    long cs_dim, long cs_tok, int state_len_max, sgdn::ci32 cache_idx, long ci_stride,
    sgdn::ci32 hsrc, sgdn::ci32 tsrc, sgdn::wbf q, sgdn::wbf k, sgdn::wbf v, sgdn::ci32 cu, int h,
    int hg, int maxq) {
  sgdn::tree_conv<4>(sgdn::TreeConvArgs{x, xpitch, wgt, bias, cstate, cs_seq, cs_dim, cs_tok,
                                        state_len_max, cache_idx, ci_stride, hsrc, tsrc, q, k, v,
                                        cu, h, hg, maxq},
                     blockIdx.x, blockIdx.y, threadIdx.x >> 5, threadIdx.x & 31);
}

// 6. Fused GDN tree16 update + gated RMSNorm + had_128 rotation + int8 quant (eliminates 30
// standalone fn_gdn_norm_r8b_sig_t256 launches/step and keeps `core` L1/L2-hot).
// QW4-W8c: Bit-exact `np_live = T*(T+1)/2` Gram skip + dynamic-T Step 5/6 loop bounds (1.15x-1.31x).
namespace qw4_tc {
template <int TM, int VS, bool NORM, bool ADV>
__device__ __forceinline__ void tree_update_nplive(const sgdn::TreeArgs &a) {
  using namespace sgdn;
  constexpr int NR = kDim / VS;
  constexpr int NT = 2 * NR;
  constexpr int NW = NT / 32;
  __shared__ __attribute__((aligned(16))) TreeLds<TM, NORM> L;
  const int n = blockIdx.x, hv = blockIdx.y, z = (VS > 1) ? (int)blockIdx.z : 0;
  const int bos = a.cu[n];
  const int T = min(a.cu[n + 1] - bos, TM);
  if (T <= 0) return;
  const int si = a.slot[n];
  if (si <= 0) return;
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int row = (tid >> 1) + z * NR, half = tid & 1, k0 = half * kHalf;
  const int hk = hv / (a.H / a.Hg);

  u16 *sp = a.state + (long)si * a.st_slot + (long)hv * a.st_head + (long)row * kDim + k0;
  float h[kHalf];
  state_load<kStateF16, kHalf>(h, sp);
  if constexpr (ADV) {
    const float *rec = a.ts_in + (long)n * a.ts_seq + (long)hv * a.ts_head;
    if (tree_advance<TM>(h, rec, a.acc[n], row, k0)) {
      state_store<kStateF16, kHalf>(sp, h);
      round_through_f16<kHalf>(h);
    }
  }

  {
    constexpr int ITEMS = (TM * kDim / 4 + NT - 1) / NT;
    constexpr int PASS = ITEMS < 3 ? ITEMS : 3;
#pragma unroll
    for (int j0 = 0; j0 < ITEMS; j0 += PASS) {
      u32x2 qw[PASS], kw[PASS];
#pragma unroll
      for (int j = 0; j < PASS; ++j) {
        const int i = tid + (j0 + j) * NT;
        if (j0 + j < ITEMS && i < T * kDim / 4) {
          const int r = i / (kDim / 4), c4 = (i % (kDim / 4)) * 4;
          const long src = ((long)(bos + r) * a.Hg + hk) * kDim + c4;
          qw[j] = *(const u32x2 *)(a.q + src);
          kw[j] = *(const u32x2 *)(a.k + src);
        }
      }
#pragma unroll
      for (int j = 0; j < PASS; ++j) {
        const int i = tid + (j0 + j) * NT;
        if (j0 + j < ITEMS && i < T * kDim / 4) {
          const int r = i / (kDim / 4), c4 = (i % (kDim / 4)) * 4;
          *(float4 *)&L.q[r][c4] = make_float4(bf_lo(qw[j].x), bf_hi(qw[j].x), bf_lo(qw[j].y), bf_hi(qw[j].y));
          *(float4 *)&L.k[r][c4] = make_float4(bf_lo(kw[j].x), bf_hi(kw[j].x), bf_lo(kw[j].y), bf_hi(kw[j].y));
        }
      }
    }
  }
  if (tid < T) {
    const long tok = bos + tid;
    const float alog = E(a.a_log[hv]);
    L.g[tid] = -alog * softplus(sgdn::bf(a.av[tok * a.ab_stride + hv]) + a.dt_bias[hv], a.sp_thr);
    L.b[tid] = sigmoid_div(sgdn::bf(a.bv[tok * a.ab_stride + hv]));
    L.anc[tid] = (int)(((u32)a.anc[tok] | 1u | (1u << tid)) & ((2u << tid) - 1u));
  }
  __syncthreads();

  constexpr int B = 2;
#pragma unroll 1
  for (int it = 0; it < (2 * TM + NW * B - 1) / (NW * B); ++it) {
    const int v0 = wave + it * NW * B;
    if (v0 >= 2 * T) break;
    float4 xv[B];
    float ss[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const int vi = min(v0 + b * NW, 2 * T - 1);
      const float *x = (vi & 1) ? &L.k[vi >> 1][4 * lane] : &L.q[vi >> 1][4 * lane];
      xv[b] = *(const float4 *)x;
      float t = xv[b].x * xv[b].x + xv[b].y * xv[b].y;
      t = t + xv[b].z * xv[b].z;
      ss[b] = t + xv[b].w * xv[b].w;
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
#pragma unroll
      for (int b = 0; b < B; ++b) ss[b] += __shfl_xor(ss[b], d, 32);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const int vi = v0 + b * NW;
      if (vi < 2 * T) {
        const bool isk = vi & 1;
        float sc = R(ss[b] + 1e-6f);
        if (!isk) sc = sc * a.scale;
        float *x = isk ? &L.k[vi >> 1][4 * lane] : &L.q[vi >> 1][4 * lane];
        *(float4 *)x = make_float4(xv[b].x * sc, xv[b].y * sc, xv[b].z * sc, xv[b].w * sc);
      }
    }
  }
  if (tid < T) {
    const u32 w = (u32)L.anc[tid];
    float p = 0.0f;
    for (int c = 0; c <= tid; ++c)
      if ((w >> c) & 1u) p = p + L.g[c];
    L.P[tid] = p;
    L.eP[tid] = E(p);
  }
  __syncthreads();

  constexpr int NP = TM * (TM + 1) / 2;
  const int np_live = (T * (T + 1)) >> 1;
  {
    const int lt = min(lane, TM - 1);
    const int anc_l = L.anc[lt];
    const float p_l = L.P[lt], b_l = L.b[lt];
#pragma unroll 1
    for (int it = 0; it < (NP + NW * B - 1) / (NW * B); ++it) {
      const int p0 = wave + it * NW * B;
      if (p0 >= np_live) break;
      float kk[B], qk[B];
      int rr[B], cc[B];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const int pi = min(p0 + b * NW, np_live - 1);
        int r = 0;
#pragma unroll
        for (int x = 1; x < TM; ++x) r += (pi >= x * (x + 1) / 2) ? 1 : 0;
        rr[b] = r;
        cc[b] = pi - r * (r + 1) / 2;
        const float4 kr = *(const float4 *)&L.k[rr[b]][4 * lane];
        const float4 kc = *(const float4 *)&L.k[cc[b]][4 * lane];
        const float4 qr = *(const float4 *)&L.q[rr[b]][4 * lane];
        float t = kr.x * kc.x + kr.y * kc.y;
        t = t + kr.z * kc.z;
        kk[b] = t + kr.w * kc.w;
        float u = qr.x * kc.x + qr.y * kc.y;
        u = u + qr.z * kc.z;
        qk[b] = u + qr.w * kc.w;
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1)
#pragma unroll
        for (int b = 0; b < B; ++b) {
          kk[b] += __shfl_xor(kk[b], d, 32);
          qk[b] += __shfl_xor(qk[b], d, 32);
        }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const int r = rr[b], c = cc[b];
        const u32 wr = (u32)__builtin_amdgcn_readlane(anc_l, r);
        const bool live = (p0 + b * NW < np_live) && ((wr >> c) & 1u);
        const float pr = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, p_l), r));
        const float pc = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, p_l), c));
        const float br = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, b_l), r));
        const float d = E(pr - pc);
        if (live && lane == 0) {
          L.M[r][c] = d * qk[b];
          if (c < r) L.A[r][c] = (br * d) * kk[b];
        }
      }
    }
  }
  __syncthreads();

  float kh[TM], qh[TM];
#pragma unroll 1
  for (int t = 0; t < T; ++t) {
    float sk = 0.0f, sq = 0.0f;
#pragma unroll
    for (int j = 0; j < kHalf; j += 4) {
      const float4 kv = *(const float4 *)&L.k[t][k0 + j];
      const float4 qv = *(const float4 *)&L.q[t][k0 + j];
      float gk = h[j] * kv.x + h[j + 1] * kv.y;
      gk = gk + h[j + 2] * kv.z;
      gk = gk + h[j + 3] * kv.w;
      float gq = h[j] * qv.x + h[j + 1] * qv.y;
      gq = gq + h[j + 2] * qv.z;
      gq = gq + h[j + 3] * qv.w;
      sk = sk + gk;
      sq = sq + gq;
      if (j == kHalf / 2 - 4) __builtin_amdgcn_sched_barrier(0);
    }
    kh[t] = pair_add(sk);
    qh[t] = pair_add(sq);
  }

  u32 vraw[TM], zraw[TM];
#pragma unroll 1
  for (int r = 0; r < T; ++r) {
    vraw[r] = a.v[((long)(bos + r) * a.H + hv) * kDim + row];
    if constexpr (NORM) zraw[r] = a.zg[((long)(bos + r) * a.H + hv) * kDim + row];
  }

  float u[TM];
#pragma unroll 1
  for (int r = 0; r < T; ++r) {
    const long tok = bos + r;
    const float vr = sgdn::bf(vraw[r]);
    float ur = L.b[r] * (vr - L.eP[r] * kh[r]);
    const u32 w = (u32)L.anc[r];
    for (int c = 0; c < r; ++c)
      if ((w >> c) & 1u) ur = ur - L.A[r][c] * u[c];
    u[r] = ur;
    float on = L.eP[r] * qh[r];
    for (int c = 0; c <= r; ++c)
      if ((w >> c) & 1u) on = on + L.M[r][c] * u[c];
    if (half == 0) a.o[(tok * a.H + hv) * kDim + row] = away16(on);
  }

  float *rec = a.ts_out + (long)n * a.ts_seq + (long)hv * a.ts_head;
  if (half == 0) {
    for (int r = 0; r < T; ++r) rec[TreeRec<TM>::U + r * kDim + row] = u[r];
  }
  if (z == 0) {
    for (int i = tid; i < T * kDim / 4; i += NT) {
      const int r = i / (kDim / 4), c4 = (i % (kDim / 4)) * 4;
      *(float4 *)&rec[TreeRec<TM>::K + r * kDim + c4] = *(const float4 *)&L.k[r][c4];
    }
    if (tid < TM) {
      rec[TreeRec<TM>::P + tid] = tid < T ? L.P[tid] : 0.0f;
      ((int *)rec)[TreeRec<TM>::A + tid] = tid < T ? L.anc[tid] : 0;
    }
  }
}
}  // namespace qw4_tc

extern "C" __global__ __launch_bounds__(256) void qw4_gdn_tree16_nr8b_f16s_k128_v128_ab1_vs1_adv0(
    sgdn::cbf q, sgdn::cbf k, sgdn::cbf v, sgdn::cbf av, sgdn::cbf bv, long ab_stride,
    sgdn::cf32 a_log, sgdn::cf32 dt_bias, sgdn::wbf state, long st_slot, long st_head,
    sgdn::ci32 slot, sgdn::wbf o, sgdn::ci32 cu, sgdn::cbf anc, sgdn::cf32 ts_in,
    sgdn::wf32 ts_out, long ts_seq, long ts_head, sgdn::ci32 acc, sgdn::cbf zg, sgdn::cf32 nw,
    float neps, int nact, int h, int hg, float scale, float sp_thr, sgdn::cbf nz, long nzs,
    sgdn::cbf nw8, sgdn::wbf nout, unsigned char *__restrict__ nq, sgdn::wf32 nsc, float neps8,
    sgdn::cf32 i8sg) {
  qw4_tc::tree_update_nplive<16, 1, false, false>(sgdn::TreeArgs{
      q, k, v, av, bv, ab_stride, a_log, dt_bias, state, st_slot, st_head, slot, o, cu, anc,
      ts_in, ts_out, ts_seq, ts_head, acc, zg, nw, neps, nact, h, hg, scale, sp_thr});
  __syncthreads();
  const int n = blockIdx.x, hv = blockIdx.y;
  const int bos = cu[n];
  const int T = min(cu[n + 1] - bos, 16);
  if (T <= 0) return;
  const sgdn::Nq8Args tail{nz, nzs, nw8, nout, nq, nsc, neps8};
  sgdn::nq8_tail<false, false, true>(o, h, tail, bos, T, hv, i8sg);
}

// Track B1: VS=2 (128t, grid=[1,16,2]) and VS=4 (64t, grid=[1,16,4]) twins of tree16_nr8b
// synchronizing per-head nq8_tail across VS slices via self-resetting i8ctr[n * h + hv].
extern "C" __global__ __launch_bounds__(128) void qw4_gdn_tree16_nr8b_f16s_k128_v128_ab1_vs2_adv0(
    sgdn::cbf q, sgdn::cbf k, sgdn::cbf v, sgdn::cbf av, sgdn::cbf bv, long ab_stride,
    sgdn::cf32 a_log, sgdn::cf32 dt_bias, sgdn::wbf state, long st_slot, long st_head,
    sgdn::ci32 slot, sgdn::wbf o, sgdn::ci32 cu, sgdn::cbf anc, sgdn::cf32 ts_in,
    sgdn::wf32 ts_out, long ts_seq, long ts_head, sgdn::ci32 acc, sgdn::cbf zg, sgdn::cf32 nw,
    float neps, int nact, int h, int hg, float scale, float sp_thr, sgdn::cbf nz, long nzs,
    sgdn::cbf nw8, sgdn::wbf nout, unsigned char *__restrict__ nq, sgdn::wf32 nsc, float neps8,
    sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  qw4_tc::tree_update_nplive<16, 2, false, false>(sgdn::TreeArgs{
      q, k, v, av, bv, ab_stride, a_log, dt_bias, state, st_slot, st_head, slot, o, cu, anc,
      ts_in, ts_out, ts_seq, ts_head, acc, zg, nw, neps, nact, h, hg, scale, sp_thr});
  const int n = blockIdx.x, hv = blockIdx.y;
  __shared__ int s_last;
  if (!i8r::arrive_last(i8ctr + n * h + hv, 2, s_last)) return;
  const int bos = cu[n];
  const int T = min(cu[n + 1] - bos, 16);
  if (T <= 0) return;
  const sgdn::Nq8Args tail{nz, nzs, nw8, nout, nq, nsc, neps8};
  sgdn::nq8_tail<false, false, true, 128>(o, h, tail, bos, T, hv, i8sg);
}

extern "C" __global__ __launch_bounds__(64) void qw4_gdn_tree16_nr8b_f16s_k128_v128_ab1_vs4_adv0(
    sgdn::cbf q, sgdn::cbf k, sgdn::cbf v, sgdn::cbf av, sgdn::cbf bv, long ab_stride,
    sgdn::cf32 a_log, sgdn::cf32 dt_bias, sgdn::wbf state, long st_slot, long st_head,
    sgdn::ci32 slot, sgdn::wbf o, sgdn::ci32 cu, sgdn::cbf anc, sgdn::cf32 ts_in,
    sgdn::wf32 ts_out, long ts_seq, long ts_head, sgdn::ci32 acc, sgdn::cbf zg, sgdn::cf32 nw,
    float neps, int nact, int h, int hg, float scale, float sp_thr, sgdn::cbf nz, long nzs,
    sgdn::cbf nw8, sgdn::wbf nout, unsigned char *__restrict__ nq, sgdn::wf32 nsc, float neps8,
    sgdn::cf32 i8sg, sgdn::wi32 i8ctr) {
  qw4_tc::tree_update_nplive<16, 4, false, false>(sgdn::TreeArgs{
      q, k, v, av, bv, ab_stride, a_log, dt_bias, state, st_slot, st_head, slot, o, cu, anc,
      ts_in, ts_out, ts_seq, ts_head, acc, zg, nw, neps, nact, h, hg, scale, sp_thr});
  const int n = blockIdx.x, hv = blockIdx.y;
  __shared__ int s_last;
  if (!i8r::arrive_last(i8ctr + n * h + hv, 4, s_last)) return;
  const int bos = cu[n];
  const int T = min(cu[n + 1] - bos, 16);
  if (T <= 0) return;
  const sgdn::Nq8Args tail{nz, nzs, nw8, nout, nq, nsc, neps8};
  sgdn::nq8_tail<false, false, true, 64>(o, h, tail, bos, T, hv, i8sg);
}

// 5. QW4-W9 (Sparse-QSA tree verify): QSA indexer Q-head Gemma-norm + RoPE at each tree node's
// true depth position (`pos3`), writing `q_out [m, 4, 128]` bf16 without mutating `ring`/`comp`
// (which `qw4_tree_qsa_commit` commits along the accepted path after verification).
// Bit-identical to the Q half of `fn_idx_q_compress_h128_v2`. grid (m, 1, 1), block 128 (4 waves).
extern "C" __global__ __launch_bounds__(128) void qw4_tree_idx_q(
    const __bf16 *__restrict__ qk, long qk_stride, const __bf16 *__restrict__ qw,
    const __bf16 *__restrict__ cos_sin, const long *__restrict__ pos3,
    __bf16 *__restrict__ q_out, int m, int sec_h, int sec_w) {
  const int t = (int)blockIdx.x;
  if (t >= m) return;
  const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const long p3[3] = {pos3[t], pos3[(long)m + t], pos3[2 * (long)m + t]};
  qw4_tc::G4 v;
  v.u2 = *(const uint2 *)(qk + (long)t * qk_stride + h * 128 + 4 * lane);
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] = (float)v.h[j];
  qw4_tc::fg_norm_rope128(x, qw, cos_sin, p3, lane, sec_h, sec_w);
  qw4_tc::G4 o;
#pragma unroll
  for (int j = 0; j < 4; ++j) o.h[j] = (__bf16)x[j];
  *(uint2 *)(q_out + ((long)t * 4 + h) * 128 + 4 * lane) = o.u2;
}
