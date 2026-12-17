// Flash-Next (FN128): the QSA selection RE-TILED for the decode / verify forms (a handful of rows a
// step) -- ADDED symbols in their own object; `flashnext_qsa` keeps its bytes. Each symbol computes
// the SAME output words as its shipped parent (flashnext_qsa.hip; the law is
// tools/capture/fn19/qsa_spec.py): the oracle is byte equality with the parent
// (tools/capture/fn128/fn128_twin.py).
//
//   fn128_qsa_topk512_k<K>  THE SELECTION LAW of `fn_qsa_topk512`, one 512-thread workgroup a row
//                           with the row's keys in REGISTERS (thread t holds the contiguous chunk
//                           [t * C, t * C + C), C <= K a multiple of 4, b128 loads): the 512th largest
//                           key T is built bit by bit from the top set bit down, 2 bits a round, by
//                           COUNTING the keys >= each candidate (every wave, one barrier a round) until
//                           the live band holds <= 512 keys (the greedy maximum v with
//                           count(>= v) >= 512 IS the 512th largest), then the band in LDS gives T
//                           by RANK in one pass (a thread a band key); then ONE
//                           block scan of (count > T, count == T) a thread writes every key > T and
//                           the first 512 - count(> T) keys == T in index order, ascending. The parent
//                           walks every visible group four times on 256 threads with LDS atomics and
//                           a serial 256-entry scan a level; the set is the same by definition (keys
//                           compared as u32 bit patterns in both: the parent's radix order).
//   fn128_qsa_score_s1      `fn_qsa_score_r32` for a tile of <= 8 rows: ONE thread a group holds
//                           the key once for every row of the tile (NS = 2 / 4 spilled: not built), the query tile
//                           only the tile's 8 rows (8 KiB, not 32), the parent's arithmetic op for op
//                           (the same expression, the same order); grid (ceil(gcap / 64), row tiles).
//   fn128_qsa_union_s       `fn_qsa_union` for a CTA of <= 8 rows (decode / verify): the union of the
//                           rows' ascending 512-lists BY RANK (binary searches in LDS) instead of a
//                           scan over every group to the CTA's last: an element owned by the lowest
//                           list holding it (or by the CTA's span [p_first / 4, p_last / 4]) lands at
//                           (# owned elements below it, every list) + its span offset; the same kslot /
//                           kmask / kbits / nkeys words. `who` is never touched (it stays zero).
//
// Built with -ffp-contract=off (saber-kbuild's `flashnext_qsa` row); no fp arithmetic here.
// Loads past a live range are CLAMPED, never predicated (the predicated-staging law).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

#define QSA_TOPK 512
#define QSA_IDX_D 128
#define QSA_IDX_H 4

__device__ __forceinline__ float qsa_bf2f(uint32_t w, int hi) {
  return __builtin_bit_cast(float, hi ? (w & 0xffff0000u) : (w << 16));
}

// ------------------------------------------------------------------------------------------ score
// grid (ceil(gcap / 64), ceil(m / rt)), block 64 * NS, rt <= 8 (trap above). Thread (g = tid & 63,
// rs = tid >> 6) holds group g's key and walks rows rs, rs + NS, ...
template <int NS>
__device__ __forceinline__ void fn128_score_body(const __bf16 *__restrict__ q,
                                                 const __bf16 *__restrict__ comp,
                                                 const int *__restrict__ bt, int max_blocks,
                                                 const long *__restrict__ pos,
                                                 float *__restrict__ scores, long sstride, int m,
                                                 int rows_per_seq, int rt) {
  __shared__ uint4 sq[8 * QSA_IDX_H * QSA_IDX_D / 8];  // 8 KiB: [row][head][128] bf16
  const int tid = threadIdx.x;
  if (rt > 8) __builtin_trap();
  const int r0 = blockIdx.y * rt;
  const int nr = min(rt, m - r0);
  if (nr <= 0) return;
  const int g0 = blockIdx.x * 64;
  long pmax = pos[r0];
  for (int i = 1; i < nr; ++i) pmax = max(pmax, pos[r0 + i]);
  const int gvis = (int)((pmax + 1) >> 2);
  if (g0 >= gvis) return;  // workgroup-uniform
  const int seq = r0 / rows_per_seq;
  for (int i = tid; i < nr * QSA_IDX_H * QSA_IDX_D / 8; i += 64 * NS)
    sq[i] = *(const uint4 *)(q + (long)r0 * QSA_IDX_H * QSA_IDX_D + (long)i * 8);
  const int gl = tid & 63, rs = tid >> 6;
  const int g = min(g0 + gl, gvis - 1);
  const long page = bt[(long)seq * max_blocks + (g >> 2)];
  const uint4 *kp = (const uint4 *)(comp + (page * 4 + (g & 3)) * QSA_IDX_D);
  uint4 kr[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) kr[i] = kp[i];
  __syncthreads();
#pragma unroll 1
  for (int rr = rs; rr < nr; rr += NS) {
    const int r = r0 + rr;
    const int vis = (int)((pos[r] + 1) >> 2);
    float s = 0.f;
#pragma unroll 1
    for (int h = 0; h < QSA_IDX_H; ++h) {
      const uint4 *qp = &sq[(rr * QSA_IDX_H + h) * (QSA_IDX_D / 8)];
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const uint4 qv = qp[i];
        const uint4 kv = kr[i];
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc = acc + qsa_bf2f(qw[j], 0) * qsa_bf2f(kw[j], 0);
          acc = acc + qsa_bf2f(qw[j], 1) * qsa_bf2f(kw[j], 1);
        }
      }
      s = s + fmaxf(acc, 0.f);
    }
    s = __fdiv_rn(s, 11.3137083053588867f);  // float32(sqrt(128))
    if (g0 + gl < vis) scores[(long)r * sstride + g0 + gl] = s;
  }
}

#define FN128_SCORE(NS)                                                                        \
  extern "C" __global__ __launch_bounds__(64 * NS) void fn128_qsa_score_s##NS(                 \
      const __bf16 *__restrict__ q, const __bf16 *__restrict__ comp, const int *__restrict__ bt, \
      int max_blocks, const long *__restrict__ pos, float *__restrict__ scores, long sstride,  \
      int m, int rows_per_seq, int rt) {                                                       \
    fn128_score_body<NS>(q, comp, bt, max_blocks, pos, scores, sstride, m, rows_per_seq, rt);  \
  }
FN128_SCORE(1)

// QW4-W5b: GFX1201 BF16 WMMA QSA indexer score for prefill tiles (rt <= 32, grid (ceil(gcap/64),
// ceil(m/rt)), block 256 = 8 waves = 2 row tiles x 4 group tiles). Exact 32 KiB XOR-swizzled LDS
// for Q (2 workgroups/CU), K held in 8 bf16x8 VGPRs per lane (zero K LDS). Same formula as
// upstream Triton `_qsa_mqa_paged_kernel`: bf16xbf16 -> f32 WMMA dot, ReLU sum over 4 heads / sqrt(128).
typedef __bf16 qsa_bf16x8 __attribute__((ext_vector_type(8)));
typedef float qsa_floatx8 __attribute__((ext_vector_type(8)));

extern "C" __global__ __launch_bounds__(256) void fn128_qsa_score_wmma_r32(
    const __bf16 *__restrict__ q, const __bf16 *__restrict__ comp, const int *__restrict__ bt,
    int max_blocks, const long *__restrict__ pos, float *__restrict__ scores, long sstride, int m,
    int rows_per_seq, int rt) {
  __shared__ uint4 sq[32 * QSA_IDX_H * (QSA_IDX_D / 8)];  // exact 32 KiB
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int r0 = blockIdx.y * rt;
  const int nr = min(rt, m - r0);
  if (nr <= 0) return;
  const int g0 = blockIdx.x * 64;
  long pmax = pos[r0];
  for (int i = 1; i < nr; ++i) pmax = max(pmax, pos[r0 + i]);
  const int gvis = (int)((pmax + 1) >> 2);
  if (g0 >= gvis) return;
  const int seq = r0 / rows_per_seq;
  // Cooperative load of Q[r0..r0+nr, 0..4, 0..128] into XOR-swizzled LDS (zero padding -> 32 KiB).
  // i in [0, 32 * 4 * 16): row = i >> 6, h = (i >> 4) & 3, vec = i & 15.
  for (int i = tid; i < 32 * QSA_IDX_H * (QSA_IDX_D / 8); i += 256) {
    const int row = i >> 6, h = (i >> 4) & 3, vec = i & 15;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (row < nr)
      v = *(const uint4 *)(q + ((long)(r0 + row) * QSA_IDX_H + h) * QSA_IDX_D + vec * 8);
    sq[(row * QSA_IDX_H + h) * 16 + (vec ^ (row & 7))] = v;
  }
  const int wm = wave >> 2;  // 0..1 (16-row tile)
  const int wn = wave & 3;   // 0..3 (16-group tile)
  const int col_local = wn * 16 + (lane & 15);
  const int g = min(g0 + col_local, gvis - 1);
  const long page = bt[(long)seq * max_blocks + (g >> 2)];
  const uint4 *kp = (const uint4 *)(comp + (page * 4 + (g & 3)) * QSA_IDX_D);
  const int kh = lane >> 4;  // 0 or 1 (k-half inside each 16-element k-step)
  qsa_bf16x8 kr[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint4 kv = kp[k * 2 + kh];
    __builtin_memcpy(&kr[k], &kv, 16);
  }
  __syncthreads();
  const int qrow = wm * 16 + (lane & 15);
  const int swiz = qrow & 7;
  qsa_floatx8 sacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int h = 0; h < QSA_IDX_H; ++h) {
    qsa_floatx8 dot = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint4 *qbase = &sq[(qrow * QSA_IDX_H + h) * 16];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4 qv = qbase[(k * 2 + kh) ^ swiz];
      qsa_bf16x8 qa;
      __builtin_memcpy(&qa, &qv, 16);
      dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qa, kr[k], dot);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) sacc[e] = sacc[e] + fmaxf(dot[e], 0.f);
  }
  const int col = g0 + col_local;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int rr = wm * 16 + kh * 8 + e;
    if (rr < nr) {
      const int r = r0 + rr;
      const int vis = (int)((pos[r] + 1) >> 2);
      if (col < vis) scores[(long)r * sstride + col] = __fdiv_rn(sacc[e], 11.3137083053588867f);
    }
  }
}

// QW4-W7: 100% bit-exact wide WMMA QSA score (128 * GSTEPS groups/CTA, ZERO duplicate K loads,
// each wave computes both 16-row tiles against the same kr[8] in registers; 1.86x faster at 8k/32k,
// 1.54x faster at 49k, 0 scratch).
template <int GSTEPS>
__device__ __forceinline__ void fn128_qsa_score_wmma_wide_body(
    const __bf16 *__restrict__ q, const __bf16 *__restrict__ comp, const int *__restrict__ bt,
    int max_blocks, const long *__restrict__ pos, float *__restrict__ scores, long sstride, int m,
    int rows_per_seq, int rt) {
  __shared__ uint4 sq[32 * QSA_IDX_H * (QSA_IDX_D / 8)];  // exact 32 KiB
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int r0 = blockIdx.y * rt;
  const int nr = min(rt, m - r0);
  if (nr <= 0) return;
  const int g_block = blockIdx.x * (128 * GSTEPS);
  long pmax = pos[r0];
  for (int i = 1; i < nr; ++i) pmax = max(pmax, pos[r0 + i]);
  const int gvis = (int)((pmax + 1) >> 2);
  if (g_block >= gvis) return;
  const int seq = r0 / rows_per_seq;
  const int q_vecs = (nr <= 16 ? 16 : 32) * QSA_IDX_H * (QSA_IDX_D / 8);
  for (int i = tid; i < q_vecs; i += 256) {
    const int row = i >> 6, h = (i >> 4) & 3, vec = i & 15;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (row < nr)
      v = *(const uint4 *)(q + ((long)(r0 + row) * QSA_IDX_H + h) * QSA_IDX_D + vec * 8);
    sq[(row * QSA_IDX_H + h) * 16 + (vec ^ (row & 7))] = v;
  }
  __syncthreads();
  const int kh = lane >> 4;
  const int l15 = lane & 15;
  const int swiz = l15 & 7;
  const int col_local = wave * 16 + l15;
  const bool half_rows = (nr <= 16);
  for (int gs = 0; gs < GSTEPS; ++gs) {
    const int g0 = g_block + gs * 128;
    if (g0 >= gvis) break;
    const int col = g0 + col_local;
    const int g = min(col, gvis - 1);
    const long page = bt[(long)seq * max_blocks + (g >> 2)];
    const uint4 *kp = (const uint4 *)(comp + (page * 4 + (g & 3)) * QSA_IDX_D);
    qsa_bf16x8 kr[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4 kv = kp[k * 2 + kh];
      __builtin_memcpy(&kr[k], &kv, 16);
    }
    if (half_rows) {
      qsa_floatx8 sacc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
      for (int h = 0; h < QSA_IDX_H; ++h) {
        qsa_floatx8 dot0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint4 *qbase0 = &sq[(l15 * QSA_IDX_H + h) * 16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int idx = (k * 2 + kh) ^ swiz;
          const uint4 qv0 = qbase0[idx];
          qsa_bf16x8 qa0;
          __builtin_memcpy(&qa0, &qv0, 16);
          dot0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qa0, kr[k], dot0);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc0[e] = sacc0[e] + fmaxf(dot0[e], 0.f);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rr0 = kh * 8 + e;
        if (rr0 < nr) {
          const int r = r0 + rr0;
          const int vis = (int)((pos[r] + 1) >> 2);
          if (col < vis) scores[(long)r * sstride + col] = __fdiv_rn(sacc0[e], 11.3137083053588867f);
        }
      }
    } else {
      qsa_floatx8 sacc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      qsa_floatx8 sacc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
      for (int h = 0; h < QSA_IDX_H; ++h) {
        qsa_floatx8 dot0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        qsa_floatx8 dot1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint4 *qbase0 = &sq[(l15 * QSA_IDX_H + h) * 16];
        const uint4 *qbase1 = &sq[((16 + l15) * QSA_IDX_H + h) * 16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int idx = (k * 2 + kh) ^ swiz;
          const uint4 qv0 = qbase0[idx];
          const uint4 qv1 = qbase1[idx];
          qsa_bf16x8 qa0, qa1;
          __builtin_memcpy(&qa0, &qv0, 16);
          __builtin_memcpy(&qa1, &qv1, 16);
          dot0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qa0, kr[k], dot0);
          dot1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qa1, kr[k], dot1);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          sacc0[e] = sacc0[e] + fmaxf(dot0[e], 0.f);
          sacc1[e] = sacc1[e] + fmaxf(dot1[e], 0.f);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rr0 = kh * 8 + e;
        if (rr0 < nr) {
          const int r = r0 + rr0;
          const int vis = (int)((pos[r] + 1) >> 2);
          if (col < vis) scores[(long)r * sstride + col] = __fdiv_rn(sacc0[e], 11.3137083053588867f);
        }
        const int rr1 = 16 + kh * 8 + e;
        if (rr1 < nr) {
          const int r = r0 + rr1;
          const int vis = (int)((pos[r] + 1) >> 2);
          if (col < vis) scores[(long)r * sstride + col] = __fdiv_rn(sacc1[e], 11.3137083053588867f);
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void fn128_qsa_score_wmma_r32_g128(
    const __bf16 *__restrict__ q, const __bf16 *__restrict__ comp, const int *__restrict__ bt,
    int max_blocks, const long *__restrict__ pos, float *__restrict__ scores, long sstride, int m,
    int rows_per_seq, int rt) {
  fn128_qsa_score_wmma_wide_body<1>(q, comp, bt, max_blocks, pos, scores, sstride, m, rows_per_seq,
                                    rt);
}

extern "C" __global__ __launch_bounds__(256) void fn128_qsa_score_wmma_r32_g512(
    const __bf16 *__restrict__ q, const __bf16 *__restrict__ comp, const int *__restrict__ bt,
    int max_blocks, const long *__restrict__ pos, float *__restrict__ scores, long sstride, int m,
    int rows_per_seq, int rt) {
  fn128_qsa_score_wmma_wide_body<4>(q, comp, bt, max_blocks, pos, scores, sstride, m, rows_per_seq,
                                    rt);
}

// ------------------------------------------------------------------------------------------ top-k
// A wave's integer sum on DPP16 row_xmask (lane ^ 8/4/2/1) + v_permlanex16 (lane ^ 16): every lane
// holds the total (FN49b's register form of the xor butterfly; integer adds: order-free).
__device__ __forceinline__ int fn128_wsum(int x) {
  x += __builtin_amdgcn_update_dpp(x, x, 0x168, 0xf, 0xf, false);
  x += __builtin_amdgcn_update_dpp(x, x, 0x164, 0xf, 0xf, false);
  x += __builtin_amdgcn_update_dpp(x, x, 0x162, 0xf, 0xf, false);
  x += __builtin_amdgcn_update_dpp(x, x, 0x161, 0xf, 0xf, false);
  x += __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
  return x;
}
__device__ __forceinline__ unsigned fn128_wor(unsigned x) {
  x |= (unsigned)__builtin_amdgcn_update_dpp((int)x, (int)x, 0x168, 0xf, 0xf, false);
  x |= (unsigned)__builtin_amdgcn_update_dpp((int)x, (int)x, 0x164, 0xf, 0xf, false);
  x |= (unsigned)__builtin_amdgcn_update_dpp((int)x, (int)x, 0x162, 0xf, 0xf, false);
  x |= (unsigned)__builtin_amdgcn_update_dpp((int)x, (int)x, 0x161, 0xf, 0xf, false);
  x |= (unsigned)__builtin_amdgcn_permlanex16((int)x, (int)x, 0x76543210u, 0xfedcba98u, false,
                                              false);
  return x;
}
// a wave's exclusive prefix of n (lane order) and its total
__device__ __forceinline__ int fn128_wexcl(int n, int lane, int &tot) {
  int incl = n;
#pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    const int u = __shfl_up(incl, s, 32);
    if (lane >= s) incl += u;
  }
  tot = __shfl(incl, 31, 32);
  return incl - n;
}

// THE SEARCH. T (the 512th largest key) is built bit by bit from the top set bit down, RB bits a
// round: a candidate's count is count(key >= candidate); the greedy maximum v with
// count(>= v) >= 512 IS the 512th largest. The LIVE BAND: after a round every key >= T + 2^(b + 1)
// counts (cu of them) and a key below T never will; the band [T, T + 2^(b + 1)) holds ct - cu keys.
// Phase 1 (every wave, keys in registers, one barrier a round) runs while the band holds more than
// BAND keys; then the band is COMPACTED into LDS and T is its (512 - cu)-th largest key, by rank.
template <int K, int NT>
__device__ __forceinline__ void fn128_topk_body(const float *__restrict__ scores, long sstride,
                                                const long *__restrict__ pos, int *__restrict__ sel,
                                                int m) {
  constexpr int NW = NT / 32;
  constexpr int RB = 2;
  constexpr int NC = (1 << RB) - 1;
  constexpr int BAND = 512;
  __shared__ int cnt[2][NC][NW];
  __shared__ unsigned orw[NW];
  __shared__ int wsum[2][NW];
  __shared__ __attribute__((aligned(16))) uint32_t band[BAND + 8];
  __shared__ uint32_t tfin;
  __shared__ int obuf[QSA_TOPK];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  if (r >= m) return;
  const int vis = (int)((pos[r] + 1) >> 2);
  int *out = sel + (long)r * QSA_TOPK;
  if (vis <= QSA_TOPK) {  // upstream's shortcut: every visible group (the parent's words)
    for (int j = tid; j < QSA_TOPK; j += NT) out[j] = j < vis ? j : -1;
    return;
  }
  // the chunk: C keys a thread (a multiple of 4: b128 loads at 16 B alignment)
  const int C = (((vis + NT - 1) / NT) + 3) & ~3;
  if (C > K) __builtin_trap();  // the host sizes K from the row stride (>= every visible count)
  const int base = tid * C;
  const uint4 *row = (const uint4 *)(scores + (long)r * sstride);
  const long lastq = (sstride >> 2) - 1;  // the row's last b128: a clamp inside the row
  uint32_t x[K];
#pragma unroll
  for (int i = 0; i < K; i += 4) {
    const long qi = min((long)((base + i) >> 2), lastq);
    const uint4 v = row[qi];
    x[i] = v.x;
    x[i + 1] = v.y;
    x[i + 2] = v.z;
    x[i + 3] = v.w;
  }
  const int nv = max(0, min(C, vis - base));  // keys [base, base + nv) are live
  // a dead key reads 0: every candidate is >= 1, so a dead key never counts in a round (the
  // band and the ordered pass test i < nv themselves: T may be +0)
  unsigned o = 0;
#pragma unroll
  for (int i = 0; i < K; ++i) {
    x[i] = (i < nv) ? x[i] : 0u;
    o |= x[i];
  }
  o = fn128_wor(o);
  if (lane == 0) orw[wave] = o;
  __syncthreads();
  const unsigned ob = fn128_wor(lane < NW ? orw[lane] : 0u);
  uint32_t T = 0;
  int b = ob ? 31 - __clz(ob) : -1;  // the highest bit still to decide
  int ct = vis, cu = 0;  // count(>= T) / count(>= T + 2^(b + 1)) (T = 0: every visible key)
  int par = 0;
  // ---- phase 1: every wave, the keys in registers
  while (b >= 0 && ct - cu > BAND) {  // block-uniform
    const int lo = max(b - RB + 1, 0);
    const int nc = (1 << (b - lo + 1)) - 1;
    int c[NC];
#pragma unroll
    for (int jj = 0; jj < NC; ++jj) {
      const uint32_t cand = T | ((uint32_t)(jj + 1) << lo);
      int n = 0;
#pragma unroll
      for (int i = 0; i < K; ++i) n += x[i] >= cand ? 1 : 0;
      c[jj] = fn128_wsum(n);
    }
    if (lane == 0) {
#pragma unroll
      for (int jj = 0; jj < NC; ++jj) cnt[par][jj][wave] = c[jj];
    }
    __syncthreads();
    int jmax = 0, v[NC];
#pragma unroll
    for (int jj = 0; jj < NC; ++jj) {
      v[jj] = fn128_wsum(lane < NW ? cnt[par][jj][lane] : 0);
      jmax += (jj < nc && v[jj] >= QSA_TOPK) ? 1 : 0;  // counts fall as j grows
    }
    int nct = ct, ncu = cu;
#pragma unroll
    for (int jj = 0; jj < NC; ++jj) {
      if (jj == jmax - 1) nct = v[jj];
      if (jj == jmax && jj < nc) ncu = v[jj];
    }
    ct = nct;
    cu = ncu;
    T |= (uint32_t)jmax << lo;
    b = lo - 1;
    par ^= 1;
  }
  if (b >= 0) {
    // ---- the band [T, U) into LDS (ct - cu <= BAND keys), in thread order
    const uint64_t U = (uint64_t)T + (2ull << b);
    int n = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) n += (i < nv && x[i] >= T && (uint64_t)x[i] < U) ? 1 : 0;
    int wt;
    const int ex = fn128_wexcl(n, lane, wt);
    if (lane == 0) wsum[par][wave] = wt;
    __syncthreads();
    const int wb = fn128_wsum(lane < wave ? wsum[par][lane] : 0);  // the waves before this one
    int at = wb + ex;
#pragma unroll
    for (int i = 0; i < K; ++i)
      if (i < nv && x[i] >= T && (uint64_t)x[i] < U) band[at++] = x[i];
    __syncthreads();
    // ---- phase 2: T = the (512 - cu)-th largest key of the band, by RANK in one pass: thread t
    // takes band key t and counts the band keys > it and >= it (LDS broadcast reads); the key
    // with #greater < k <= #greater-or-equal is T (every thread that finds it writes the same
    // bits). One barrier instead of a round a remaining bit (t16 / t17: ~1-3 us a round).
    {
      const int nl = ct - cu;
      const int kk = QSA_TOPK - cu;  // 1 <= kk <= nl (ct >= 512)
      // the band padded to a multiple of 8 with +0 (a pad is never > a key; it is >= a key only
      // when the key is +0, and those pads are taken back out)
      const int nl8 = (nl + 7) & ~7;
      if (tid < nl8 - nl) band[nl + tid] = 0u;
      __syncthreads();
      if (tid < nl) {
        const uint32_t key = band[tid];
        int gt = 0, ge = 0;
        const uint4 *b4 = (const uint4 *)band;
        for (int e = 0; e < nl8 / 4; e += 2) {
          const uint4 v0 = b4[e], v1 = b4[e + 1];
          gt += (v0.x > key) + (v0.y > key) + (v0.z > key) + (v0.w > key) + (v1.x > key) +
                (v1.y > key) + (v1.z > key) + (v1.w > key);
          ge += (v0.x >= key) + (v0.y >= key) + (v0.z >= key) + (v0.w >= key) + (v1.x >= key) +
                (v1.y >= key) + (v1.z >= key) + (v1.w >= key);
        }
        if (key == 0u) ge -= nl8 - nl;
        if (gt < kk && ge >= kk) tfin = key;
      }
    }
    __syncthreads();
    T = tfin;
  }
  // ---- the ordered pass: every key > T, and the first `need` keys == T in index order
  int ngt = 0, neq = 0;
#pragma unroll
  for (int i = 0; i < K; ++i) {
    ngt += (i < nv && x[i] > T) ? 1 : 0;
    neq += (i < nv && x[i] == T) ? 1 : 0;
  }
  int tg, te;
  const int xg = fn128_wexcl(ngt, lane, tg), xe = fn128_wexcl(neq, lane, te);
  if (lane == 0) {
    cnt[par][0][wave] = tg;
    cnt[par][1][wave] = te;
  }
  __syncthreads();
  const int gt_tot = fn128_wsum(lane < NW ? cnt[par][0][lane] : 0);
  const int gb = fn128_wsum(lane < wave ? cnt[par][0][lane] : 0);
  const int eb = fn128_wsum(lane < wave ? cnt[par][1][lane] : 0);
  const int gt_base = gb + xg, eq_base = eb + xe;
  const int need = QSA_TOPK - gt_tot;  // >= 1
  int at = gt_base + min(eq_base, need);
  int er = eq_base;
#pragma unroll
  for (int i = 0; i < K; ++i) {
    if (i < nv) {
      const bool eq = x[i] == T;
      const bool take = x[i] > T || (eq && er < need);
      er += eq ? 1 : 0;
      if (take) obuf[at++] = base + i;
    }
  }
  // the row written from LDS in one coalesced pass
  __syncthreads();
  for (int j = tid; j < QSA_TOPK; j += NT) out[j] = obuf[j];
}

#define FN128_TOPK(K)                                                                       \
  extern "C" __global__ __launch_bounds__(512) void fn128_qsa_topk512_k##K(                 \
      const float *__restrict__ scores, long sstride, const long *__restrict__ pos,         \
      int *__restrict__ sel, int m) {                                                       \
    fn128_topk_body<K, 512>(scores, sstride, pos, sel, m);                                  \
  }
FN128_TOPK(8)
FN128_TOPK(16)
FN128_TOPK(32)

// QW4-W6c: 8-bit LDS histogram top-512 at 256 threads (8 waves, 1-2 radix rounds instead of 10-14,
// BAND=256 => 4x less phase-2 rank work, 2x higher CU occupancy). 100% bit-exact to `fn_qsa_topk512`.
template <int K>
__device__ __forceinline__ void fn128_topk_h8_body(const float *__restrict__ scores, long sstride,
                                                   const long *__restrict__ pos, int *__restrict__ sel,
                                                   int m) {
  constexpr int NT = 256;
  constexpr int NW = NT / 32;
  constexpr int BAND = 256;
  __shared__ int hist[256];
  __shared__ int wsum[2][NW];
  __shared__ unsigned orw[NW];
  __shared__ int pick[3];
  __shared__ __attribute__((aligned(16))) uint32_t band[BAND + 8];
  __shared__ uint32_t tfin;
  __shared__ int obuf[QSA_TOPK];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  if (r >= m) return;
  const int vis = (int)((pos[r] + 1) >> 2);
  int *out = sel + (long)r * QSA_TOPK;
  if (vis <= QSA_TOPK) {
    for (int j = tid; j < QSA_TOPK; j += NT) out[j] = j < vis ? j : -1;
    return;
  }
  const int C = (((vis + NT - 1) / NT) + 3) & ~3;
  if (C > K) __builtin_trap();
  const int base = tid * C;
  const uint4 *row = (const uint4 *)(scores + (long)r * sstride);
  const long lastq = (sstride >> 2) - 1;
  uint32_t x[K];
#pragma unroll
  for (int i = 0; i < K; i += 4) {
    const long qi = min((long)((base + i) >> 2), lastq);
    const uint4 v = row[qi];
    x[i] = v.x;
    x[i + 1] = v.y;
    x[i + 2] = v.z;
    x[i + 3] = v.w;
  }
  const int nv = max(0, min(C, vis - base));
  unsigned o = 0;
#pragma unroll
  for (int i = 0; i < K; ++i) {
    x[i] = (i < nv) ? x[i] : 0u;
    o |= x[i];
  }
  o = fn128_wor(o);
  if (lane == 0) orw[wave] = o;
  __syncthreads();
  const unsigned ob = fn128_wor(lane < NW ? orw[lane] : 0u);
  uint32_t T = 0;
  int b = ob ? 31 - __clz(ob) : -1;
  int ct = vis, cu = 0;
  // ---- phase 1: 8-bit LDS histogram (1-2 rounds instead of 10-14)
  while (b >= 0 && ct - cu > BAND) {
    const int lo = max(b - 7, 0);
    const uint64_t U = (uint64_t)T + (2ull << b);
    hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < K; ++i) {
      if (i < nv && x[i] >= T && (uint64_t)x[i] < U) {
        atomicAdd(&hist[(x[i] >> lo) & 255u], 1);
      }
    }
    __syncthreads();
    const int bin = 255 - tid;
    const int c = hist[bin];
    int wt;
    const int ex = fn128_wexcl(c, lane, wt);
    if (lane == 0) wsum[0][wave] = wt;
    __syncthreads();
    const int wb = fn128_wsum(lane < wave ? wsum[0][lane] : 0);
    const int excl = wb + ex;
    const int incl = excl + c;
    if (cu + excl < QSA_TOPK && cu + incl >= QSA_TOPK) {
      pick[0] = bin;
      pick[1] = cu + excl;
      pick[2] = cu + incl;
    }
    __syncthreads();
    T |= (uint32_t)pick[0] << lo;
    cu = pick[1];
    ct = pick[2];
    b = lo - 1;
  }
  if (b >= 0) {
    const uint64_t U = (uint64_t)T + (2ull << b);
    int n = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) n += (i < nv && x[i] >= T && (uint64_t)x[i] < U) ? 1 : 0;
    int wt;
    const int ex = fn128_wexcl(n, lane, wt);
    if (lane == 0) wsum[0][wave] = wt;
    __syncthreads();
    const int wb = fn128_wsum(lane < wave ? wsum[0][lane] : 0);
    int at = wb + ex;
#pragma unroll
    for (int i = 0; i < K; ++i)
      if (i < nv && x[i] >= T && (uint64_t)x[i] < U) band[at++] = x[i];
    __syncthreads();
    {
      const int nl = ct - cu;
      const int kk = QSA_TOPK - cu;
      const int nl8 = (nl + 7) & ~7;
      if (tid < nl8 - nl) band[nl + tid] = 0u;
      __syncthreads();
      if (tid < nl) {
        const uint32_t key = band[tid];
        int gt = 0, ge = 0;
        const uint4 *b4 = (const uint4 *)band;
        for (int e = 0; e < nl8 / 4; e += 2) {
          const uint4 v0 = b4[e], v1 = b4[e + 1];
          gt += (v0.x > key) + (v0.y > key) + (v0.z > key) + (v0.w > key) + (v1.x > key) +
                (v1.y > key) + (v1.z > key) + (v1.w > key);
          ge += (v0.x >= key) + (v0.y >= key) + (v0.z >= key) + (v0.w >= key) + (v1.x >= key) +
                (v1.y >= key) + (v1.z >= key) + (v1.w >= key);
        }
        if (key == 0u) ge -= nl8 - nl;
        if (gt < kk && ge >= kk) tfin = key;
      }
    }
    __syncthreads();
    T = tfin;
  }
  int ngt = 0, neq = 0;
#pragma unroll
  for (int i = 0; i < K; ++i) {
    ngt += (i < nv && x[i] > T) ? 1 : 0;
    neq += (i < nv && x[i] == T) ? 1 : 0;
  }
  int tg, te;
  const int xg = fn128_wexcl(ngt, lane, tg), xe = fn128_wexcl(neq, lane, te);
  if (lane == 0) {
    wsum[0][wave] = tg;
    wsum[1][wave] = te;
  }
  __syncthreads();
  const int gt_tot = fn128_wsum(lane < NW ? wsum[0][lane] : 0);
  const int gb = fn128_wsum(lane < wave ? wsum[0][lane] : 0);
  const int eb = fn128_wsum(lane < wave ? wsum[1][lane] : 0);
  const int gt_base = gb + xg, eq_base = eb + xe;
  const int need = QSA_TOPK - gt_tot;
  int at = gt_base + min(eq_base, need);
  int er = eq_base;
#pragma unroll
  for (int i = 0; i < K; ++i) {
    if (i < nv) {
      const bool eq = x[i] == T;
      const bool take = x[i] > T || (eq && er < need);
      er += eq ? 1 : 0;
      if (take) obuf[at++] = base + i;
    }
  }
  __syncthreads();
  for (int j = tid; j < QSA_TOPK; j += NT) out[j] = obuf[j];
}

#define FN128_TOPK_H8(K)                                                                       \
  extern "C" __global__ __launch_bounds__(256) void fn128_qsa_topk512_h8_k##K(                 \
      const float *__restrict__ scores, long sstride, const long *__restrict__ pos,            \
      int *__restrict__ sel, int m) {                                                          \
    fn128_topk_h8_body<K>(scores, sstride, pos, sel, m);                                       \
  }
FN128_TOPK_H8(8)
FN128_TOPK_H8(16)
FN128_TOPK_H8(32)
// the 131,072 band (32,768 groups): 32 keys a thread at 1,024 threads (64 at 512 held its
// predicates in SGPRs and spilled)
extern "C" __global__ __launch_bounds__(1024) void fn128_qsa_topk512_k32_t1024(
    const float *__restrict__ scores, long sstride, const long *__restrict__ pos,
    int *__restrict__ sel, int m) {
  fn128_topk_body<32, 1024>(scores, sstride, pos, sel, m);
}

// ------------------------------------------------------------------------------------------ union
#define U128_ROWS 8

// lower_bound over the first n entries of an ascending LDS list
__device__ __forceinline__ int fn128_lb(const int *L, int n, int x) {
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (L[mid] < x)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

// grid (ncta), block U128_NT. The parent's arguments; a CTA of more than 8 rows is refused (trap:
// the host routes those to the parent).
template <int U128_NT>
__device__ __forceinline__ void fn128_union_body(
    const int *__restrict__ sel, const long *__restrict__ pos, int m, int R, int cps,
    const int *__restrict__ bt, int max_blocks, unsigned *__restrict__ who, long wstride,
    int *__restrict__ kslot, unsigned *__restrict__ kmask, unsigned char *__restrict__ kbits,
    int *__restrict__ nkeys, long kstride) {
  __shared__ int L[U128_ROWS][QSA_TOPK];
  __shared__ int op[U128_ROWS][QSA_TOPK + 1];  // owned prefix: op[r][j] = owned among L[r][0, j)
  __shared__ unsigned char own[U128_ROWS][QSA_TOPK];
  __shared__ int len[U128_ROWS];
  __shared__ long spos[U128_ROWS];
  __shared__ unsigned char kmb[4 * (U128_ROWS * QSA_TOPK + 16) + 48];  // a key's row mask (<= 8 bits)
  (void)who;
  (void)wstride;
  const int c = blockIdx.x, tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  const int r0 = c * R, nr = min(R, m - r0);
  if (nr <= 0) {
    if (tid == 0) nkeys[c] = 0;
    return;
  }
  if (nr > U128_ROWS) __builtin_trap();
  const int seq = c / cps;
  if (tid < nr) spos[tid] = pos[r0 + tid];
  if (tid < U128_ROWS) len[tid] = 0;
  for (int i = tid; i < nr * QSA_TOPK; i += U128_NT) {
    const int rr = i / QSA_TOPK, j = i - rr * QSA_TOPK;
    L[rr][j] = sel[(long)(r0 + rr) * QSA_TOPK + j];
  }
  __syncthreads();
  // a list = its valid (>= 0) ascending prefix; -1 only pads its tail
  for (int i = tid; i < nr * QSA_TOPK; i += U128_NT) {
    const int rr = i / QSA_TOPK, j = i - rr * QSA_TOPK;
    if (L[rr][j] >= 0 && (j == QSA_TOPK - 1 || L[rr][j + 1] < 0)) len[rr] = j + 1;
  }
  __syncthreads();
  const long p_first = spos[0], p_last = spos[nr - 1];
  const int g_span = (int)(p_first >> 2), g_last = (int)(p_last >> 2);
  const int ns = g_last - g_span + 1;
  if (ns > 16) __builtin_trap();  // a decode CTA's rows are consecutive positions: ns <= 3
  // phase 1: ownership -- a list element below the span is owned by the lowest list holding it
  for (int i = tid; i < nr * QSA_TOPK; i += U128_NT) {
    const int rr = i / QSA_TOPK, j = i - rr * QSA_TOPK;
    unsigned char ow = 0;
    if (j < len[rr]) {
      const int x = L[rr][j];
      ow = x < g_span ? 1 : 0;
      for (int q = 0; q < rr && ow; ++q) {
        const int k = fn128_lb(L[q], len[q], x);
        if (k < len[q] && L[q][k] == x) ow = 0;
      }
    }
    own[rr][j] = ow;
  }
  __syncthreads();
  // phase 2: the owned prefix of each list (one wave a list, 16 ballots of 32)
  if (wave < nr) {
    int run = 0;
    for (int b = 0; b < QSA_TOPK; b += 32) {
      const int f = own[wave][b + lane];
      const unsigned bal = (unsigned)__ballot(f);
      op[wave][b + lane] = run + __popc(bal & ((1u << lane) - 1u));
      run += __popc(bal);
    }
    if (lane == 0) op[wave][QSA_TOPK] = run;
  }
  __syncthreads();
  int nown = 0;
  for (int q = 0; q < nr; ++q) nown += op[q][len[q]];
  const int nu = nown + ns;
  const int nk = 4 * (nu - 1) + (int)(p_last & 3) + 1;
  const int nkp = (nk + 47) / 48 * 48;
  int *ks = kslot + (long)c * kstride;
  unsigned *km = kmask + (long)c * kstride;
  const int *btr = bt + (long)seq * max_blocks;
  // phase 3a: every owned list element -> its union position, row mask and four keys
  for (int i = tid; i < nr * QSA_TOPK; i += U128_NT) {
    const int rr = i / QSA_TOPK, j = i - rr * QSA_TOPK;
    if (j < len[rr] && own[rr][j]) {
      const int x = L[rr][j];
      int u = 0;
      unsigned wv = 0;
      for (int q = 0; q < nr; ++q) {
        const int k = fn128_lb(L[q], len[q], x);
        u += op[q][k];
        if (k < len[q] && L[q][k] == x) wv |= 1u << q;
      }
      const int page = btr[x >> 2];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {  // x < g_span: every token of the group is <= p_last
        ks[4 * u + jj] = page * 16 + 4 * (x & 3) + jj;
        km[4 * u + jj] = wv;
        kmb[4 * u + jj] = (unsigned char)wv;
      }
    }
  }
  // phase 3b: the span's groups (always kept) at nown + their offset; the open-group tails
  for (int s = tid; s < ns; s += U128_NT) {
    const int x = g_span + s;
    unsigned wv = 0;
    for (int q = 0; q < nr; ++q) {
      const int k = fn128_lb(L[q], len[q], x);
      if (k < len[q] && L[q][k] == x) wv |= 1u << q;
    }
    const int u = nown + s;
    const int page = btr[x >> 2];
    for (int jj = 0; jj < 4; ++jj) {
      const long t = 4L * x + jj;
      if (t > p_last) break;
      unsigned msk = wv;
      for (int q = 0; q < nr; ++q) {
        const long pq = spos[q];
        const long ts = ((pq + 1) >> 2) << 2;
        if (t >= ts && t <= pq) msk |= 1u << q;
      }
      ks[4 * u + jj] = page * 16 + 4 * (x & 3) + jj;
      km[4 * u + jj] = msk;
      kmb[4 * u + jj] = (unsigned char)msk;
    }
  }
  for (int k = nk + tid; k < nkp; k += U128_NT) {
    ks[k] = 0;
    km[k] = 0u;
    kmb[k] = 0;
  }
  if (tid == 0) nkeys[c] = nk;
  __syncthreads();
  // the attention's mask bytes [nkp / 8][32]: byte (b, q) bit e = row q may attend key 8b + e; as
  // words (q = 4w .. 4w + 3), rows past 7 carry no bit
  unsigned *kb = (unsigned *)(kbits + (long)c * kstride * 4);
  for (int i = tid; i < (nkp / 8) * 8; i += U128_NT) {
    const int b = i >> 3, w = i & 7;
    unsigned v = 0u;
    if (w < 2) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const unsigned mb = kmb[8 * b + e];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) v |= ((mb >> (4 * w + qq)) & 1u) << (8 * qq + e);
      }
    }
    kb[i] = v;
  }
}

#define FN128_UNION(NAME, NT)                                                                   \
  extern "C" __global__ __launch_bounds__(NT) void NAME(                                        \
      const int *__restrict__ sel, const long *__restrict__ pos, int m, int R, int cps,         \
      const int *__restrict__ bt, int max_blocks, unsigned *__restrict__ who, long wstride,     \
      int *__restrict__ kslot, unsigned *__restrict__ kmask, unsigned char *__restrict__ kbits, \
      int *__restrict__ nkeys, long kstride) {                                                  \
    fn128_union_body<NT>(sel, pos, m, R, cps, bt, max_blocks, who, wstride, kslot, kmask, kbits,  \
                         nkeys, kstride);                                                       \
  }
FN128_UNION(fn128_qsa_union_s, 512)
FN128_UNION(fn128_qsa_union_s1k, 1024)

// QW4-W8a: 100% bit-exact LDS bitmap QSA union for nr <= 16, g_span <= 16384 (ctx <= 65536).
// Eliminates O(nr * 512 * log(512)) serial binary searches -> O(g_span / NT) (2.6x-7.9x faster),
// and lifts the 8-row cap to 16 rows (unlocking ancestor9 m=10 and best16 m=16 on decode).
#define BM128_MAX_GROUPS 16384

template <int NT>
__device__ __forceinline__ void fn128_union_bm_body(
    const int *__restrict__ sel, const long *__restrict__ pos, int m, int R, int cps,
    const int *__restrict__ bt, int max_blocks, unsigned *__restrict__ who, long wstride,
    int *__restrict__ kslot, unsigned *__restrict__ kmask, unsigned char *__restrict__ kbits,
    int *__restrict__ nkeys, long kstride) {
  constexpr int NW = NT / 32;
  __shared__ unsigned bm32[BM128_MAX_GROUPS / 2];  // 32 KiB: two 16-bit row masks per u32
  __shared__ unsigned span_m[16];
  __shared__ long spos[16];
  __shared__ int wcnt[NW];
  __shared__ unsigned short u_mask[8192];          // 16 KiB: up to 16 * 512 unique groups
  __shared__ unsigned short tail_m[64];
  (void)who;
  (void)wstride;

  const int c = blockIdx.x, tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  const int r0 = c * R, nr = min(R, m - r0);
  if (nr <= 0) {
    if (tid == 0) nkeys[c] = 0;
    return;
  }
  if (nr > 16) __builtin_trap();
  const int seq = c / cps;
  if (tid < nr) spos[tid] = pos[r0 + tid];
  if (tid < 16) span_m[tid] = 0u;
  __syncthreads();

  const long p_first = spos[0], p_last = spos[nr - 1];
  const int g_span = (int)(p_first >> 2), g_last = (int)(p_last >> 2);
  const int ns = g_last - g_span + 1;
  if (ns > 16 || g_span > BM128_MAX_GROUPS) __builtin_trap();

  int *ks = kslot + (long)c * kstride;
  unsigned *km = kmask + (long)c * kstride;
  const int *btr = bt + (long)seq * max_blocks;
  const unsigned lmask = (1u << lane) - 1u;
  int nown = 0;

  // Track B2: O(1) fast path for nr == 1 (b=1 w=1): sel[r0*512..+512] is already strictly
  // ascending distinct group indices, skipping bm32 zeroing, atomics, and O(ctx) scan barriers.
  if (nr == 1 && NT == QSA_TOPK) {
    const int x = sel[(long)r0 * QSA_TOPK + tid];
    const bool has = (x >= 0 && x < g_span);
    if (x == g_span) span_m[0] = 1u;
    const unsigned bal = (unsigned)__ballot(has);
    if (lane == 0) wcnt[wave] = __popc(bal);
    __syncthreads();
    const int tile_tot = fn128_wsum(lane < NW ? wcnt[lane] : 0);
    if (tile_tot > 0) {
      const int woff = fn128_wsum(lane < wave ? wcnt[lane] : 0);
      if (has) {
        const int u = woff + __popc(bal & lmask);
        u_mask[u] = 1u;
        const int page = btr[x >> 2];
        const int kbase = page * 16 + 4 * (x & 3);
        *(int4 *)(ks + 4 * u) = make_int4(kbase, kbase + 1, kbase + 2, kbase + 3);
        *(uint4 *)(km + 4 * u) = make_uint4(1u, 1u, 1u, 1u);
      }
      nown = tile_tot;
    }
    __syncthreads();
  } else {
    const int nwords = (g_span + 1) >> 1;
    for (int i = tid; i < nwords; i += NT) bm32[i] = 0u;
    __syncthreads();

    for (int i = tid; i < nr * QSA_TOPK; i += NT) {
      const int rr = i >> 9;
      const int x = sel[(long)(r0 + rr) * QSA_TOPK + (i & 511)];
      if (x >= 0) {
        if (x < g_span) {
          atomicOr(&bm32[x >> 1], (1u << rr) << ((x & 1) * 16));
        } else if (x <= g_last) {
          atomicOr(&span_m[x - g_span], 1u << rr);
        }
      }
    }
    __syncthreads();

    for (int base = 0; base < g_span; base += NT) {
      const int x = base + tid;
      unsigned wv = 0u;
      if (x < g_span) {
        const unsigned word = bm32[x >> 1];
        wv = (x & 1) ? (word >> 16) : (word & 0xFFFFu);
      }
      const bool has = (wv != 0u);
      const unsigned bal = (unsigned)__ballot(has);
      if (lane == 0) wcnt[wave] = __popc(bal);
      __syncthreads();
      const int tile_tot = fn128_wsum(lane < NW ? wcnt[lane] : 0);
      if (tile_tot > 0) {
        const int woff = fn128_wsum(lane < wave ? wcnt[lane] : 0);
        if (has) {
          const int u = nown + woff + __popc(bal & lmask);
          u_mask[u] = (unsigned short)wv;
          const int page = btr[x >> 2];
          const int kbase = page * 16 + 4 * (x & 3);
          *(int4 *)(ks + 4 * u) = make_int4(kbase, kbase + 1, kbase + 2, kbase + 3);
          *(uint4 *)(km + 4 * u) = make_uint4(wv, wv, wv, wv);
        }
        nown += tile_tot;
      }
      __syncthreads();
    }
  }

  const int nu = nown + ns;
  const int nk = 4 * (nu - 1) + (int)(p_last & 3) + 1;
  const int nkp = (nk + 47) / 48 * 48;
  if (tid < 64) tail_m[tid] = 0;
  __syncthreads();

  for (int s = tid; s < ns; s += NT) {
    const int x = g_span + s;
    const unsigned wv = span_m[s];
    const int u = nown + s;
    const int page = btr[x >> 2];
    for (int jj = 0; jj < 4; ++jj) {
      const long t = 4L * x + jj;
      if (t > p_last) break;
      unsigned msk = wv;
      for (int q = 0; q < nr; ++q) {
        const long pq = spos[q];
        const long ts = ((pq + 1) >> 2) << 2;
        if (t >= ts && t <= pq) msk |= 1u << q;
      }
      ks[4 * u + jj] = page * 16 + 4 * (x & 3) + jj;
      km[4 * u + jj] = msk;
      tail_m[4 * s + jj] = (unsigned short)msk;
    }
  }
  for (int k = nk + tid; k < nkp; k += NT) {
    ks[k] = 0;
    km[k] = 0u;
  }
  if (tid == 0) nkeys[c] = nk;
  __syncthreads();

  unsigned *kb = (unsigned *)(kbits + (long)c * kstride * 4);
  const int nwords_out = (nkp >> 3) * 8;
  const int nown_keys = nown * 4;
  const int active_w = (nr + 3) >> 2;
  for (int i = tid; i < nwords_out; i += NT) {
    const int b = i >> 3, w = i & 7;
    unsigned v = 0u;
    if (w < active_w) {
      const int k0 = b * 8;
      if (k0 + 7 < nown_keys) {
        const unsigned m0 = u_mask[2 * b];
        const unsigned m1 = u_mask[2 * b + 1];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
          const unsigned bit0 = (m0 >> (4 * w + qq)) & 1u;
          const unsigned bit1 = (m1 >> (4 * w + qq)) & 1u;
          const unsigned byte_v = (bit0 ? 0x0Fu : 0u) | (bit1 ? 0xF0u : 0u);
          v |= byte_v << (8 * qq);
        }
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int kk = k0 + e;
          unsigned mb = 0u;
          if (kk < nown_keys) mb = u_mask[kk >> 2];
          else if (kk < nk) mb = tail_m[kk - nown_keys];
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) v |= ((mb >> (4 * w + qq)) & 1u) << (8 * qq + e);
        }
      }
    }
    kb[i] = v;
  }
}

extern "C" __global__ __launch_bounds__(512) void fn128_qsa_union_bm(
    const int *__restrict__ sel, const long *__restrict__ pos, int m, int R, int cps,
    const int *__restrict__ bt, int max_blocks, unsigned *__restrict__ who, long wstride,
    int *__restrict__ kslot, unsigned *__restrict__ kmask, unsigned char *__restrict__ kbits,
    int *__restrict__ nkeys, long kstride) {
  fn128_union_bm_body<512>(sel, pos, m, R, cps, bt, max_blocks, who, wstride, kslot, kmask, kbits,
                           nkeys, kstride);
}

// QW4-W9 (Sparse-QSA tree verify): union of top-512 committed prefix groups (< pos0 >> 2) plus
// local tail [4*(pos0>>2) .. pos0 + nr - 1] with exact tree ancestor bitmask `anc[0..nr)` on the
// `nr` speculative tree nodes [pos0 .. pos0 + nr - 1]. `pos[r0]` carries the root position `pos0`.
// Uses fast 32 KiB LDS bitmap for `g_span <= 16384` (ctx <= 65536) and `who` fallback above 64k.
extern "C" __global__ __launch_bounds__(512) void fn128_qsa_union_bm_tree(
    const int *__restrict__ sel, const long *__restrict__ pos, int m, int R, int cps,
    const int *__restrict__ bt, int max_blocks, unsigned *__restrict__ who, long wstride,
    int *__restrict__ kslot, unsigned *__restrict__ kmask, unsigned char *__restrict__ kbits,
    int *__restrict__ nkeys, long kstride, const unsigned short *__restrict__ anc) {
  constexpr int NT = 512, NW = NT / 32;
  __shared__ unsigned bm32[BM128_MAX_GROUPS / 2];  // 32 KiB
  __shared__ unsigned short sanc[16];
  __shared__ int wcnt[NW];
  __shared__ unsigned short u_mask[8192];          // 16 KiB: up to 16 * 512 unique groups
  __shared__ unsigned short tail_m[64];

  const int c = blockIdx.x, tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  const int r0 = c * R, nr = min(R, m - r0);
  if (nr <= 0) {
    if (tid == 0) nkeys[c] = 0;
    return;
  }
  if (nr > 16) __builtin_trap();
  const int seq = c / cps;
  if (tid < nr) sanc[tid] = anc[r0 + tid];
  __syncthreads();

  const long pos0 = pos[r0];
  const long p_last = pos0 + nr - 1;
  const int g_span = (int)(pos0 >> 2), g_last = (int)(p_last >> 2);
  const int ns = g_last - g_span + 1;
  if (ns > 16) __builtin_trap();

  int *ks = kslot + (long)c * kstride;
  unsigned *km = kmask + (long)c * kstride;
  const int *btr = bt + (long)seq * max_blocks;
  const unsigned lmask = (1u << lane) - 1u;
  int nown = 0;

  if (g_span <= BM128_MAX_GROUPS) {
    const int nwords = (g_span + 1) >> 1;
    for (int i = tid; i < nwords; i += NT) bm32[i] = 0u;
    __syncthreads();

    for (int i = tid; i < nr * QSA_TOPK; i += NT) {
      const int rr = i >> 9;
      const int x = sel[(long)(r0 + rr) * QSA_TOPK + (i & 511)];
      if (x >= 0 && x < g_span) {
        atomicOr(&bm32[x >> 1], (1u << rr) << ((x & 1) * 16));
      }
    }
    __syncthreads();

    for (int base = 0; base < g_span; base += NT) {
      const int x = base + tid;
      unsigned wv = 0u;
      if (x < g_span) {
        const unsigned word = bm32[x >> 1];
        wv = (x & 1) ? (word >> 16) : (word & 0xFFFFu);
      }
      const bool has = (wv != 0u);
      const unsigned bal = (unsigned)__ballot(has);
      if (lane == 0) wcnt[wave] = __popc(bal);
      __syncthreads();
      const int tile_tot = fn128_wsum(lane < NW ? wcnt[lane] : 0);
      if (tile_tot > 0) {
        const int woff = fn128_wsum(lane < wave ? wcnt[lane] : 0);
        if (has) {
          const int u = nown + woff + __popc(bal & lmask);
          u_mask[u] = (unsigned short)wv;
          const int page = btr[x >> 2];
          const int kbase = page * 16 + 4 * (x & 3);
          *(int4 *)(ks + 4 * u) = make_int4(kbase, kbase + 1, kbase + 2, kbase + 3);
          *(uint4 *)(km + 4 * u) = make_uint4(wv, wv, wv, wv);
        }
        nown += tile_tot;
      }
      __syncthreads();
    }
  } else {
    unsigned *w = who + (long)c * wstride;
    for (int i = tid; i < nr * QSA_TOPK; i += NT) {
      const int rr = i >> 9;
      const int x = sel[(long)(r0 + rr) * QSA_TOPK + (i & 511)];
      if (x >= 0 && x < g_span) atomicOr(&w[x], 1u << rr);
    }
    __threadfence_block();
    __syncthreads();

    for (int base = 0; base < g_span; base += NT) {
      const int x = base + tid;
      const unsigned wv = (x < g_span) ? atomicExch(&w[x], 0u) : 0u;
      const bool has = (wv != 0u);
      const unsigned bal = (unsigned)__ballot(has);
      if (lane == 0) wcnt[wave] = __popc(bal);
      __syncthreads();
      const int tile_tot = fn128_wsum(lane < NW ? wcnt[lane] : 0);
      if (tile_tot > 0) {
        const int woff = fn128_wsum(lane < wave ? wcnt[lane] : 0);
        if (has) {
          const int u = nown + woff + __popc(bal & lmask);
          u_mask[u] = (unsigned short)wv;
          const int page = btr[x >> 2];
          const int kbase = page * 16 + 4 * (x & 3);
          *(int4 *)(ks + 4 * u) = make_int4(kbase, kbase + 1, kbase + 2, kbase + 3);
          *(uint4 *)(km + 4 * u) = make_uint4(wv, wv, wv, wv);
        }
        nown += tile_tot;
      }
      __syncthreads();
    }
  }

  const int nu = nown + ns;
  const int nk = 4 * (nu - 1) + (int)(p_last & 3) + 1;
  const int nkp = (nk + 47) / 48 * 48;
  if (tid < 64) tail_m[tid] = 0;
  __syncthreads();

  const unsigned all_rows = (1u << nr) - 1u;
  for (int s = tid; s < ns; s += NT) {
    const int x = g_span + s;
    const int u = nown + s;
    const int page = btr[x >> 2];
    for (int jj = 0; jj < 4; ++jj) {
      const long t = 4L * x + jj;
      if (t > p_last) break;
      unsigned msk = 0u;
      if (t < pos0) {
        msk = all_rows;
      } else {
        const int j = (int)(t - pos0);
        for (int q = 0; q < nr; ++q) {
          const unsigned aw = ((unsigned)sanc[q] & ((2u << q) - 1u)) | (1u << q);
          if ((aw >> j) & 1u) msk |= 1u << q;
        }
      }
      ks[4 * u + jj] = page * 16 + 4 * (x & 3) + jj;
      km[4 * u + jj] = msk;
      tail_m[4 * s + jj] = (unsigned short)msk;
    }
  }
  for (int k = nk + tid; k < nkp; k += NT) {
    ks[k] = 0;
    km[k] = 0u;
  }
  if (tid == 0) nkeys[c] = nk;
  __syncthreads();

  unsigned *kb = (unsigned *)(kbits + (long)c * kstride * 4);
  const int nwords_out = (nkp >> 3) * 8;
  const int nown_keys = nown * 4;
  const int active_w = (nr + 3) >> 2;
  for (int i = tid; i < nwords_out; i += NT) {
    const int b = i >> 3, w = i & 7;
    unsigned v = 0u;
    if (w < active_w) {
      const int k0 = b * 8;
      if (k0 + 7 < nown_keys) {
        const unsigned m0 = u_mask[2 * b];
        const unsigned m1 = u_mask[2 * b + 1];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
          const unsigned bit0 = (m0 >> (4 * w + qq)) & 1u;
          const unsigned bit1 = (m1 >> (4 * w + qq)) & 1u;
          const unsigned byte_v = (bit0 ? 0x0Fu : 0u) | (bit1 ? 0xF0u : 0u);
          v |= byte_v << (8 * qq);
        }
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int kk = k0 + e;
          unsigned mb = 0u;
          if (kk < nown_keys) mb = u_mask[kk >> 2];
          else if (kk < nk) mb = tail_m[kk - nown_keys];
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) v |= ((mb >> (4 * w + qq)) & 1u) << (8 * qq + e);
        }
      }
    }
    kb[i] = v;
  }
}
