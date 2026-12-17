// I8-TRUNK-B7: the had_128 arm's merged in-projection with the rotation + int8 quant IN THE A STAGING
// (object `flashnext_trunk8i_s128`; every other object byte-identical).
//
// B6's `fn86i_t8_rq8bw8_sfx_m<MR>_ldc` (flashnext_trunk8i.hip at I8R_HB 128) rotates + quantizes the whole
// [MR, 2048] row block into LDS, one workgroup barrier, then the iu8 chain at BN 64 (one fragment a wave, a 4-tile
// weight ring). Census (B7 h7a): +1.8 us a launch at b1, +6.7 at b8 over the fp8 cell. Here the workgroup stages
// the row block in passes of 16 blocks (one block = one 1 x 128 act group = one had_128 block = 8 threads), tile
// group by tile group (a group = PF K tiles), one LDS-only barrier a group that staged, the next group's bf16 rows
// loaded before this group's WMMAs; BN 128 (two fragments a wave, the fp8 cell's width) with a 2-tile ring.
//   a block's 8 threads hold k [kt * 128 + c * 16, + 16), c = tid & 7: exactly B6's layout inside a block (k-bits
//   0..3 in the thread, 4..6 = lane bits 0..2), so the arithmetic is `i8r_stage_rows`' row() element for element:
//   x * signs, the had_128 stages (i8s_fwht128_t16, same order / roundings), x 128^-1/2, amax over 16 + lane xor
//   1 / 2 / 4, s = amax / 127 (a real division), rne codes clamped to +-127 (i8s_pack16); the iu8 chain per column
//   is `i8r_gemm_n64`'s (a zero i32 tile a 128-K, acc = fma(f32(tile), as, acc) in kt order, bf16(acc * ws)).
//   THE BYTE LAW: == B6's rq8b sfx cell == i8tb_ref rot_fwht(hb=128) + q8g + gemm_ref (i8tb_gate.py `b6,b7`).
//   fn86i_t8_rq8gw8_sfx_n128_m<MR>_ldc   MR 1 / 4 / 8 / 16; B6's argument list with nbx8 = N8 / 128;
//                                        grid (N8 / 128 + suffix tiles of 64) x ceil(M / 16)
// The template also carries the per-wave form (WG false) and BN 64 (NF 1) the probe priced; I8S_NOSTAGE is a
// timing control only.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

typedef float floatx8 __attribute__((ext_vector_type(8)));
typedef int intx8 __attribute__((ext_vector_type(8)));
typedef int intx2 __attribute__((ext_vector_type(2)));
typedef unsigned int uint2_t __attribute__((ext_vector_type(2)));
typedef unsigned int uint4_t __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8v __attribute__((ext_vector_type(8)));

__device__ __forceinline__ intx8 i8s_wmma(uint2_t a, uint2_t b, intx8 c) {
  intx2 av, bv;
  __builtin_memcpy(&av, &a, 8);
  __builtin_memcpy(&bv, &b, 8);
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, c, false);
}
__device__ __forceinline__ int i8s_acc_row(int lane, int e) { return (lane >> 4) * 8 + e; }
// flashnext_trunk8i.hip's i8_pack16, line for line
__device__ __forceinline__ uint4_t i8s_pack16(const float *v, float s) {
  uint4_t out;
#pragma unroll
  for (int wd = 0; wd < 4; ++wd) {
    unsigned int packed = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float q = s > 0.f ? rintf(v[wd * 4 + e] / s) : 0.f;
      q = fminf(fmaxf(q, -127.f), 127.f);
      packed |= ((unsigned int)((int)q) & 0xffu) << (e * 8);
    }
    out[wd] = packed;
  }
  return out;
}
// flashnext_trunk8i.hip's i8_fwht128_t16 (I8R_DPP 0: lane exchanges on ds_bpermute), line for line
__device__ __forceinline__ void i8s_fwht128_t16(float v[16]) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const int h = 1 << b;
#pragma unroll
    for (int e = 0; e < 16; ++e)
      if (!(e & h)) {
        const float x = v[e], y = v[e + h];
        v[e] = x + y;
        v[e + h] = x - y;
      }
  }
#pragma unroll
  for (int b = 0; b < 3; ++b) {
    const int h = 1 << b;
    const bool up = lane & h;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const float o = __shfl_xor(v[e], h, 32);
      v[e] = up ? o - v[e] : v[e] + o;
    }
  }
}
// a wave's LDS writes visible to its own later reads (no workgroup barrier)
__device__ __forceinline__ void i8s_wave_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

#define I8S_K 2048
#define I8S_PF 4
#ifndef I8S_LDQ
#define I8S_LDQ (I8S_K + 16)
#endif

// a pass = BP blocks (WG: the workgroup's 16, one per 8 threads; wave: the wave's 4); blocks run kt-major, row-minor
template <int MR, bool WG>
struct I8sPass {
  static constexpr int BP = WG ? 16 : 4;
  bf16x8v xa, xb;
  float4 sg[4];
  int r, kt;
  bool live;
  __device__ __forceinline__ void load(const __bf16 *__restrict__ a, const float *__restrict__ sgp, int pass,
                                       int m0, int nr) {
    const int t = WG ? (int)threadIdx.x : (int)(threadIdx.x & 31);
    const int b = pass * BP + (t >> 3);
    kt = b / MR;
    r = b % MR;
    live = r < nr;
    const int j0 = kt * 128 + (t & 7) * 16;
    const __bf16 *p = a + (long)(m0 + (live ? r : 0)) * I8S_K + j0;
    xa = *(const bf16x8v *)p;
    xb = *(const bf16x8v *)(p + 8);
#pragma unroll
    for (int e = 0; e < 4; ++e) sg[e] = *(const float4 *)(sgp + j0 + e * 4);
  }
  __device__ __forceinline__ void stage(unsigned char *sq, float *ss) const {
    if (!live) return;  // uniform over the block's 8 lanes (one block = one row)
    const int lane = threadIdx.x & 31;
    float v[16];
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
      const float4 s4 = sg[e >> 2];
      v[e] = (float)(e < 8 ? xa[e] : xb[e - 8]) * s4.x;
      v[e + 1] = (float)(e < 8 ? xa[e + 1] : xb[e - 7]) * s4.y;
      v[e + 2] = (float)(e < 8 ? xa[e + 2] : xb[e - 6]) * s4.z;
      v[e + 3] = (float)(e < 8 ? xa[e + 3] : xb[e - 5]) * s4.w;
    }
    i8s_fwht128_t16(v);
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] *= 0.08838834764831845f;
    float am = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(v[e]));
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) am = fmaxf(am, __shfl_xor(am, d, 32));
    const float s = am / 127.f;
    *(uint4_t *)(sq + r * I8S_LDQ + kt * 128 + (lane & 7) * 16) = i8s_pack16(v, s);
    if ((lane & 7) == 0) ss[r * 16 + kt] = s;
  }
};
__device__ __forceinline__ void i8s_wg_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// WG = false: each wave stages its own copy (wave-private LDS, no workgroup barrier); WG = true: the workgroup
// stages one copy, tile group by tile group, one LDS-only barrier a group that staged (never a whole-row prologue).
template <int MR, bool WG, int NF = 1, int PF = I8S_PF>
__device__ __forceinline__ void i8s_gemm_n64(const __bf16 *__restrict__ A, const float *__restrict__ sg,
                                             const unsigned char *__restrict__ W,
                                             const float *__restrict__ Ws, __bf16 *__restrict__ C, int M,
                                             int N, long LDC, int bx, int by) {
  constexpr int BM = 16, BN = 64 * NF, KSTEP = 8, KT = I8S_K / 128, NG = KT / PF;
  constexpr int BP = I8sPass<MR, WG>::BP, NP = MR * KT / BP, PPG = NP >= NG ? NP / NG : 1;
  constexpr int NCOPY = WG ? 1 : 4;
  static_assert(KT % PF == 0 && (MR * KT) % BP == 0, "passes tile the row block");
  __shared__ unsigned char sq_all[NCOPY][MR * I8S_LDQ];
  __shared__ float ss_all[NCOPY][MR * 16];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  unsigned char *sq = sq_all[WG ? 0 : wave];
  float *ss = ss_all[WG ? 0 : wave];
  const int n0 = bx * BN;
  const int m0 = by * BM;
  if (m0 >= M) return;
  const int nr = min(MR, M - m0);
  const unsigned char *bbase = W + ((long)(n0 / 16) + wave) * (long)I8S_K * 16
                               + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  constexpr long FSTRIDE = 4L * I8S_K * 16;  // fragment f = columns n0 + (wave + 4 f) * 16
  I8sPass<MR, WG> ps[PPG];
#pragma unroll
  for (int q = 0; q < PPG; ++q) ps[q].load(A, sg, q, m0, nr);
  int wcol[NF];
  float wsv[NF];
#pragma unroll
  for (int f = 0; f < NF; ++f) {
    wcol[f] = n0 + (wave + 4 * f) * 16 + (lane & 15);
    wsv[f] = Ws[min(wcol[f], N - 1)];
  }
  uint2_t rb[PF][NF][KSTEP];
  auto fetch = [&](int p, int kt) {
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks)
        rb[p][f][ks] = *(const uint2_t *)(bbase + f * FSTRIDE + ((long)kt * KSTEP + ks) * 256);
  };
#pragma unroll
  for (int p = 0; p < PF; ++p) fetch(p, p);
  const int ar = min(lane & 15, MR - 1);
  const unsigned char *arow = sq + ar * I8S_LDQ + (lane >> 4) * 8;
  floatx8 acc[NF];
#pragma unroll
  for (int f = 0; f < NF; ++f)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[f][e] = 0.f;
#pragma unroll 1
  for (int g = 0; g < NG; ++g) {
    if (g * PPG < NP) {
#ifndef I8S_NOSTAGE  // timing control only: codes left unwritten
#pragma unroll
      for (int q = 0; q < PPG; ++q) ps[q].stage(sq, ss);
#endif
      if ((g + 1) * PPG < NP) {
#pragma unroll
        for (int q = 0; q < PPG; ++q) ps[q].load(A, sg, (g + 1) * PPG + q, m0, nr);
      }
      if (WG)
        i8s_wg_sync();
      else
        i8s_wave_sync();
    }
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      const int kt = g * PF + p;
      intx8 tile[NF];
#pragma unroll
      for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e) tile[f][e] = 0;
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks) {
        const uint2_t av = *(const uint2_t *)(arow + kt * 128 + ks * 16);
#pragma unroll
        for (int f = 0; f < NF; ++f) tile[f] = i8s_wmma(av, rb[p][f][ks], tile[f]);
      }
      fetch(p, min(kt + PF, KT - 1));
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rr = i8s_acc_row(lane, e);
        const float as = (m0 + rr < M && rr < MR) ? ss[rr * 16 + kt] : 0.f;
#pragma unroll
        for (int f = 0; f < NF; ++f) acc[f][e] = __builtin_fmaf((float)tile[f][e], as, acc[f][e]);
      }
    }
  }
#pragma unroll
  for (int f = 0; f < NF; ++f)
    if (wcol[f] < N) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = m0 + i8s_acc_row(lane, e);
        if (row < M) C[(long)row * LDC + wcol[f]] = (__bf16)(acc[f][e] * wsv[f]);
      }
    }
}

// ---- family 4's bf16 suffix part (flashnext_trunk8.hip's `fn86_bgemm_m16_ldc_part`, line for line)
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ floatx8 vg_wmma(bf16x8 a, bf16x8 b, floatx8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
#define FB_NW 4
#define FB_UNR 8
__device__ __forceinline__ void fn86_bgemm_m16_ldc_part(const __bf16 *__restrict__ a,
                                                        const __bf16 *__restrict__ w,
                                                        __bf16 *__restrict__ c, int m, int n,
                                                        int k, int ldc, int bx, int by) {
  constexpr int MF = 1;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int n0 = (bx * FB_NW + wave) * 16;
  const int m0 = by * 16;
  const int row = lane & 15, kh = (lane >> 4) * 8;
  const bool live = n0 < n;
  const __bf16 *ap[MF];
#pragma unroll
  for (int mf = 0; mf < MF; ++mf) ap[mf] = a + (long)min(m0 + mf * 16 + row, m - 1) * k + kh;
  const __bf16 *wp = w + (long)min(n0 + row, n - 1) * k + kh;
  floatx8 acc[MF];
#pragma unroll
  for (int mf = 0; mf < MF; ++mf)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[mf][e] = 0.f;
  const int ksteps = live ? k / 16 : 0;
  int ks = 0;
  for (; ks + FB_UNR <= ksteps; ks += FB_UNR) {
    bf16x8 af[MF][FB_UNR], wf[FB_UNR];
#pragma unroll
    for (int u = 0; u < FB_UNR; ++u) {
#pragma unroll
      for (int mf = 0; mf < MF; ++mf) af[mf][u] = *(const bf16x8 *)(ap[mf] + (ks + u) * 16);
      wf[u] = *(const bf16x8 *)(wp + (ks + u) * 16);
    }
#pragma unroll
    for (int u = 0; u < FB_UNR; ++u)
#pragma unroll
      for (int mf = 0; mf < MF; ++mf) acc[mf] = vg_wmma(af[mf][u], wf[u], acc[mf]);
  }
  for (; ks < ksteps; ++ks) {
    const bf16x8 wv = *(const bf16x8 *)(wp + ks * 16);
#pragma unroll
    for (int mf = 0; mf < MF; ++mf)
      acc[mf] = vg_wmma(*(const bf16x8 *)(ap[mf] + ks * 16), wv, acc[mf]);
  }
  const int col = n0 + (lane & 15);
  if (!live || col >= n) return;
#pragma unroll
  for (int mf = 0; mf < MF; ++mf)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = m0 + mf * 16 + (lane >> 4) * 8 + e;
      if (r < m) c[(long)r * ldc + col] = (__bf16)acc[mf][e];
    }
}

#define I8S_SFX(NM, MR, WG, ...)                                                                     \
  extern "C" __global__ __launch_bounds__(128) void NM(                                          \
      const __bf16 *__restrict__ a, const float *__restrict__ sg,                                \
      const unsigned char *__restrict__ w8, const float *__restrict__ ws8,                       \
      __bf16 *__restrict__ c, int m, int n8, int k, int ldc, int nbx8,                           \
      const __bf16 *__restrict__ w16, __bf16 *__restrict__ cs, int ns) {                         \
    const int bx = (int)blockIdx.x, by = (int)blockIdx.y;                                        \
    if (bx < nbx8) {                                                                             \
      i8s_gemm_n64<MR, WG, ##__VA_ARGS__>(a, sg, w8, ws8, c, m, n8, (long)ldc, bx, by);                         \
      return;                                                                                    \
    }                                                                                            \
    fn86_bgemm_m16_ldc_part(a, w16, cs, m, ns, k, ldc, bx - nbx8, by);                           \
  }
// shipped: the workgroup-staged form at BN 128 (two fragments a wave), a 2-tile weight ring -- the probe's winner
// (b7time, IC-cold, us a launch at M 1 / 4 / 8: fp8 24.20 / 24.42 / 24.85, B6 rq8b 25.73 / 26.84 / 33.50, this
// 24.64 / 24.17 / 25.14; the per-wave form at BN 64 25.73 / 27.27, the BN 64 workgroup form 25.80 / 25.65 / 26.82,
// a 4-tile ring at BN 128 25.06 / 29.79 / 51.73)
I8S_SFX(fn86i_t8_rq8gw8_sfx_n128_m1_ldc, 1, true, 2, 2)
I8S_SFX(fn86i_t8_rq8gw8_sfx_n128_m4_ldc, 4, true, 2, 2)
I8S_SFX(fn86i_t8_rq8gw8_sfx_n128_m8_ldc, 8, true, 2, 2)

// QW4-W8c: Low-LDS (4.5 KiB vs 34 KiB -> 4x occupancy), BN=64 (64 blocks on N8=4096 -> full GPU),
// NT weight ring, 100% bit-exact to fn86i_t8_rq8gw8_sfx_n128_m16_ldc (same had_128 + i8s_pack16 +
// i8s_wmma + fma order + fn86_bgemm_m16_ldc_part suffix).
template <int MR, int NF, bool NT>
__device__ __forceinline__ void i8s_gemm_ring_n64(
    const __bf16 *__restrict__ A, const float *__restrict__ sg,
    const unsigned char *__restrict__ W, const float *__restrict__ Ws,
    __bf16 *__restrict__ C, int M, int N, int K, long LDC, int bx, int by) {
  constexpr int BM = 16, BN = 64 * NF, BK = 128, LDA = BK + 8, KSTEP = 8;
  __shared__ unsigned char sA[2][BM * LDA];  // 4,352 B
  __shared__ float sAs[2][BM];               // 128 B
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int n0 = bx * BN, m0 = by * BM;
  if (m0 >= M) return;
  const int nr = min(MR, M - m0);
  const int ktiles = K / BK;

  const unsigned char *bbase = W + ((long)(n0 / 16) + wave) * (long)K * 16
                               + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  const long fstride = 4L * (long)K * 16;

  int wcol[NF];
  float wsv[NF];
#pragma unroll
  for (int f = 0; f < NF; ++f) {
    wcol[f] = n0 + (wave + 4 * f) * 16 + (lane & 15);
    wsv[f] = Ws[min(wcol[f], N - 1)];
  }

  const int sr = tid >> 3;   // 0..15
  const int sc8 = tid & 7;   // 0..7
  const bool slive = sr < nr;
  const int srow = m0 + (slive ? sr : 0);

  bf16x8v xa, xb;
  float4 sgv[4];
  auto fetch_a = [&](int kt) {
    const int j0 = kt * BK + sc8 * 16;
    const __bf16 *p = A + (long)srow * K + j0;
    xa = *(const bf16x8v *)p;
    xb = *(const bf16x8v *)(p + 8);
#pragma unroll
    for (int e = 0; e < 4; ++e) sgv[e] = *(const float4 *)(sg + j0 + e * 4);
  };
  auto put_a = [&](int buf) {
    if (!slive) return;
    float v[16];
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
      const float4 s4 = sgv[e >> 2];
      v[e]     = (float)(e < 8 ? xa[e]     : xb[e - 8]) * s4.x;
      v[e + 1] = (float)(e < 8 ? xa[e + 1] : xb[e - 7]) * s4.y;
      v[e + 2] = (float)(e < 8 ? xa[e + 2] : xb[e - 6]) * s4.z;
      v[e + 3] = (float)(e < 8 ? xa[e + 3] : xb[e - 5]) * s4.w;
    }
    i8s_fwht128_t16(v);
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] *= 0.08838834764831845f;
    float am = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(v[e]));
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) am = fmaxf(am, __shfl_xor(am, d, 32));
    const float s = am / 127.f;
    *(uint4_t *)(&sA[buf][sr * LDA + sc8 * 16]) = i8s_pack16(v, s);
    if (sc8 == 0) sAs[buf][sr] = s;
  };

  uint2_t b0[NF][KSTEP], b1[NF][KSTEP];
  auto fetch_b = [&](uint2_t (&dst)[NF][KSTEP], int kt) {
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks) {
        const uint2_t *bp = (const uint2_t *)(bbase + f * fstride + ((long)kt * KSTEP + ks) * 256);
        if constexpr (NT) dst[f][ks] = __builtin_nontemporal_load(bp);
        else dst[f][ks] = *bp;
      }
  };

  floatx8 acc[NF];
#pragma unroll
  for (int f = 0; f < NF; ++f)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[f][e] = 0.f;

  fetch_a(0);
  fetch_b(b0, 0);
  put_a(0);
  i8s_wg_sync();

  const int ar = min(lane & 15, MR - 1);
  const int kh = (lane >> 4) * 8;

  for (int kt = 0; kt < ktiles; ++kt) {
    const int buf = kt & 1;
    const bool more = kt + 1 < ktiles;
    if (more) {
      fetch_a(kt + 1);
      if (buf == 0) fetch_b(b1, kt + 1);
      else fetch_b(b0, kt + 1);
    }
    intx8 tile[NF];
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
      for (int e = 0; e < 8; ++e) tile[f][e] = 0;
    const unsigned char *ap = &sA[buf][ar * LDA + kh];
#pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks) {
      const uint2_t av = *(const uint2_t *)(ap + ks * 16);
#pragma unroll
      for (int f = 0; f < NF; ++f)
        tile[f] = i8s_wmma(av, (buf == 0) ? b0[f][ks] : b1[f][ks], tile[f]);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rr = i8s_acc_row(lane, e);
      const float as = (rr < nr) ? sAs[buf][rr] : 0.f;
#pragma unroll
      for (int f = 0; f < NF; ++f) acc[f][e] = __builtin_fmaf((float)tile[f][e], as, acc[f][e]);
    }
    if (more) {
      put_a(buf ^ 1);
      i8s_wg_sync();
    }
  }

#pragma unroll
  for (int f = 0; f < NF; ++f)
    if (wcol[f] < N) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = m0 + i8s_acc_row(lane, e);
        if (row < M) C[(long)row * LDC + wcol[f]] = (__bf16)(acc[f][e] * wsv[f]);
      }
    }
}

extern "C" __global__ __launch_bounds__(128) void fn86i_t8_rq8gw8_sfx_n128_m16_ldc(
    const __bf16 *__restrict__ a, const float *__restrict__ sg,
    const unsigned char *__restrict__ w8, const float *__restrict__ ws8,
    __bf16 *__restrict__ c, int m, int n8, int k, int ldc, int nbx8,
    const __bf16 *__restrict__ w16, __bf16 *__restrict__ cs, int ns) {
  const int bx = (int)blockIdx.x, by = (int)blockIdx.y;
  if (bx < nbx8) {
    i8s_gemm_ring_n64<16, 2, true>(a, sg, w8, ws8, c, m, n8, k, (long)ldc, bx, by);
    return;
  }
  fn86_bgemm_m16_ldc_part(a, w16, cs, m, ns, k, ldc, bx - nbx8, by);
}

extern "C" __global__ __launch_bounds__(128) void fn86i_t8_rq8gw8_sfx_n64_m8_ldc(
    const __bf16 *__restrict__ a, const float *__restrict__ sg,
    const unsigned char *__restrict__ w8, const float *__restrict__ ws8,
    __bf16 *__restrict__ c, int m, int n8, int k, int ldc, int nbx8,
    const __bf16 *__restrict__ w16, __bf16 *__restrict__ cs, int ns) {
  const int bx = (int)blockIdx.x, by = (int)blockIdx.y;
  if (bx < nbx8) {
    i8s_gemm_ring_n64<8, 1, true>(a, sg, w8, ws8, c, m, n8, k, (long)ldc, bx, by);
    return;
  }
  fn86_bgemm_m16_ldc_part(a, w16, cs, m, ns, k, ldc, bx - nbx8, by);
}

extern "C" __global__ __launch_bounds__(128) void fn86i_t8_rq8gw8_sfx_n64_m16_ldc(
    const __bf16 *__restrict__ a, const float *__restrict__ sg,
    const unsigned char *__restrict__ w8, const float *__restrict__ ws8,
    __bf16 *__restrict__ c, int m, int n8, int k, int ldc, int nbx8,
    const __bf16 *__restrict__ w16, __bf16 *__restrict__ cs, int ns) {
  const int bx = (int)blockIdx.x, by = (int)blockIdx.y;
  if (bx < nbx8) {
    i8s_gemm_ring_n64<16, 1, true>(a, sg, w8, ws8, c, m, n8, k, (long)ldc, bx, by);
    return;
  }
  fn86_bgemm_m16_ldc_part(a, w16, cs, m, ns, k, ldc, bx - nbx8, by);
}

// Multi-M-tile (MT = 2, BM = 32, BN = 64, NT weight ring) fused had_128 + W8 GEMM + BF16 suffix
// for M in 17..32 (b=4..8): reads each W tile ONCE across both M-tiles and eliminates 80 launches/step.
__device__ __forceinline__ void i8s_gemm_ring_n64_mt2(
    const __bf16 *__restrict__ A, const float *__restrict__ sg,
    const unsigned char *__restrict__ W, const float *__restrict__ Ws,
    __bf16 *__restrict__ C, int M, int N, int K, long LDC, int bx) {
  constexpr int BM = 32, BN = 64, BK = 128, LDA = BK + 8, KSTEP = 8;
  __shared__ unsigned char sA[2][BM * LDA];  // 8,704 B
  __shared__ float sAs[2][BM];               // 256 B
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int n0 = bx * BN;
  const int ktiles = K / BK;

  const unsigned char *bbase = W + ((long)(n0 / 16) + wave) * (long)K * 16
                               + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  const int wcol = n0 + wave * 16 + (lane & 15);
  const float wsv = Ws[min(wcol, N - 1)];

  const int sr = tid >> 3;   // 0..15 (handles row sr and sr + 16)
  const int sc8 = tid & 7;   // 0..7
  const bool slive0 = sr < M;
  const bool slive1 = (sr + 16) < M;
  const int srow0 = slive0 ? sr : 0;
  const int srow1 = slive1 ? (sr + 16) : 0;

  bf16x8v xa0, xb0, xa1, xb1;
  float4 sgv[4];
  auto fetch_a = [&](int kt) {
    const int j0 = kt * BK + sc8 * 16;
    const __bf16 *p0 = A + (long)srow0 * K + j0;
    const __bf16 *p1 = A + (long)srow1 * K + j0;
    xa0 = *(const bf16x8v *)p0;
    xb0 = *(const bf16x8v *)(p0 + 8);
    xa1 = *(const bf16x8v *)p1;
    xb1 = *(const bf16x8v *)(p1 + 8);
#pragma unroll
    for (int e = 0; e < 4; ++e) sgv[e] = *(const float4 *)(sg + j0 + e * 4);
  };
  auto quant_put = [&](int buf, int dst_r, bool live, const bf16x8v &xa, const bf16x8v &xb) {
    if (!live) return;
    float v[16];
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
      const float4 s4 = sgv[e >> 2];
      v[e]     = (float)(e < 8 ? xa[e]     : xb[e - 8]) * s4.x;
      v[e + 1] = (float)(e < 8 ? xa[e + 1] : xb[e - 7]) * s4.y;
      v[e + 2] = (float)(e < 8 ? xa[e + 2] : xb[e - 6]) * s4.z;
      v[e + 3] = (float)(e < 8 ? xa[e + 3] : xb[e - 5]) * s4.w;
    }
    i8s_fwht128_t16(v);
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] *= 0.08838834764831845f;
    float am = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(v[e]));
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) am = fmaxf(am, __shfl_xor(am, d, 32));
    const float s = am / 127.f;
    *(uint4_t *)(&sA[buf][dst_r * LDA + sc8 * 16]) = i8s_pack16(v, s);
    if (sc8 == 0) sAs[buf][dst_r] = s;
  };
  auto put_a = [&](int buf) {
    quant_put(buf, sr, slive0, xa0, xb0);
    quant_put(buf, sr + 16, slive1, xa1, xb1);
  };

  uint2_t b0[KSTEP], b1[KSTEP];
  auto fetch_b = [&](uint2_t (&dst)[KSTEP], int kt) {
#pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks)
      dst[ks] = __builtin_nontemporal_load((const uint2_t *)(bbase + ((long)kt * KSTEP + ks) * 256));
  };

  floatx8 acc0, acc1;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    acc0[e] = 0.f;
    acc1[e] = 0.f;
  }

  fetch_a(0);
  fetch_b(b0, 0);
  put_a(0);
  i8s_wg_sync();

  const int ar = lane & 15;
  const int kh = (lane >> 4) * 8;

  for (int kt = 0; kt < ktiles; ++kt) {
    const int buf = kt & 1;
    const bool more = kt + 1 < ktiles;
    if (more) {
      fetch_a(kt + 1);
      if (buf == 0) fetch_b(b1, kt + 1);
      else fetch_b(b0, kt + 1);
    }
    intx8 t0 = {0, 0, 0, 0, 0, 0, 0, 0};
    intx8 t1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const unsigned char *ap0 = &sA[buf][ar * LDA + kh];
    const unsigned char *ap1 = &sA[buf][(ar + 16) * LDA + kh];
#pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks) {
      const uint2_t bv = (buf == 0) ? b0[ks] : b1[ks];
      t0 = i8s_wmma(*(const uint2_t *)(ap0 + ks * 16), bv, t0);
      t1 = i8s_wmma(*(const uint2_t *)(ap1 + ks * 16), bv, t1);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rr = i8s_acc_row(lane, e);
      const float as0 = (rr < M) ? sAs[buf][rr] : 0.f;
      const float as1 = (rr + 16 < M) ? sAs[buf][rr + 16] : 0.f;
      acc0[e] = __builtin_fmaf((float)t0[e], as0, acc0[e]);
      acc1[e] = __builtin_fmaf((float)t1[e], as1, acc1[e]);
    }
    if (more) {
      put_a(buf ^ 1);
      i8s_wg_sync();
    }
  }

  if (wcol < N) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r0 = i8s_acc_row(lane, e);
      if (r0 < M) C[(long)r0 * LDC + wcol] = (__bf16)(acc0[e] * wsv);
      if (r0 + 16 < M) C[(long)(r0 + 16) * LDC + wcol] = (__bf16)(acc1[e] * wsv);
    }
  }
}

extern "C" __global__ __launch_bounds__(128) void fn86i_t8_rq8gw8_sfx_n64_mt2_ldc(
    const __bf16 *__restrict__ a, const float *__restrict__ sg,
    const unsigned char *__restrict__ w8, const float *__restrict__ ws8,
    __bf16 *__restrict__ c, int m, int n8, int k, int ldc, int nbx8,
    const __bf16 *__restrict__ w16, __bf16 *__restrict__ cs, int ns) {
  const int bx = (int)blockIdx.x;
  if (bx < nbx8) {
    i8s_gemm_ring_n64_mt2(a, sg, w8, ws8, c, m, n8, k, (long)ldc, bx);
    return;
  }
  fn86_bgemm_m16_ldc_part(a, w16, cs, m, ns, k, ldc, bx - nbx8, 0);
  if (m > 16) fn86_bgemm_m16_ldc_part(a, w16, cs, m, ns, k, ldc, bx - nbx8, 1);
}
