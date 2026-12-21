// I8-TRUNK-B1: the rotated int8 trunk (FITQ plain8 form, I8-TRUNK A's `r8` arm) -- iu8 twins of the
// W8A8 trunk bodies + the rotation producer. Its own code object so `flashnext_trunk8` /
// `flashnext_t8far` / `dflash_gemm` keep their bytes.
//
// Numerics (tools/capture/i8t/i8tq.py `r8`; the pack `tools/pack/i8r_pack.py`):
//   W  int8 [N, K] per output row (q = rne(W' / s), |q| <= 127), s = fp16(amax / 127) carried as an fp32
//      [N] row scale; W' = (W * signs) @ H_2048 blockwise along K; preshuffled like the e4m3 trunk
//      (mtp8::preshuffle: byte (n / 16) * K * 16 + (k / 16) * 256 + (n % 16) * 16 + k % 16).
//   A  int8 [M, K] per 1 x 128 group along K (q = rne(x' / s), s = amax / 127, s == 0 -> codes 0) of the
//      ROTATED input x' = (x * signs) @ H_2048 (the same signs as the weight's K).
//
//   fn_i8r_rot_q8_g2048       the producer quant: grid (K / 2048, M), block 256. x (bf16) -> x * signs ->
//                             FWHT-2048 (stages k-bit 0..10, each stage a + b / a - b in fp32) -> x
//                             0.02209708691207961f (2048^-1/2) -> int8 codes + fp32 1x128 scales, and
//                             (xr != null) the rotated row as bf16 (the family-2 consumers' input).
//                             THE BYTE LAW: == tools/capture/i8tb/i8tb_ref.py `rot_fwht` + `q8g`.
//   fn_t8i_a8w8_bs128_ldc     the iu8 twin of fn_t8_a8w8_bs128_ldc / dflash_gemm_a8w8_bs128_m16n128k128
//                             (BN 128, grid N / 128 x ceil(M / 16)): per 128-K tile 8 iu8 WMMAs into a
//                             fresh i32 tile (exact: |sum| <= 128 x 127^2 < 2^24), then
//                             acc = fma(float(tile), as, acc); the store is bf16(acc * ws[col]).
//   fn111i_t8_a8w8_n64_ldc    the same body at BN 64 (the out / o projection's FN111 cell).
//   fn86i_t8_q8w8_n64_ldc     family 2's form: the int8 act quant in the A staging (bf16 input that is
//                             ALREADY rotated -- the producer's `xr`), BN 64, no bf16 suffix.
//                             THE BYTE LAW for all three: == i8tb_ref.py `gemm_ref` (fp32 tile chain).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "i8r_rot.h"

// I8-TRUNK-B6: I8R_HB = the Hadamard block of the ROTATING bodies (the producer quant + the rq8 cells).
// 2048 (default) = this object as shipped by B1..B5; 128 = `flashnext_trunk8i_b128` (#includes this file):
// the had_128 block rotation (i8r_rot.h `rot8_b128`'s law), its symbols renamed (`fn_i8r_rot_q8_b128`,
// `*_rq8bw8_*`), and the rotation-agnostic bodies (a8w8 / q8w8 / p8w8) left to this object.
#ifndef I8R_HB
#define I8R_HB 2048
#endif
#if I8R_HB != 2048 && I8R_HB != 128
#error "I8R_HB: 2048 or 128"
#endif

typedef float floatx8 __attribute__((ext_vector_type(8)));
typedef int intx8 __attribute__((ext_vector_type(8)));
typedef int intx2 __attribute__((ext_vector_type(2)));
typedef unsigned int uint2_t __attribute__((ext_vector_type(2)));
typedef unsigned int uint4_t __attribute__((ext_vector_type(4)));

#define I8_BM 16
#define I8_BK 128
#define I8_NW 4
#define I8_NT (I8_NW * 32)

__device__ __forceinline__ intx8 i8_wmma(uint2_t a, uint2_t b, intx8 c) {
  intx2 av, bv;
  __builtin_memcpy(&av, &a, 8);
  __builtin_memcpy(&bv, &b, 8);
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, c, false);
}
__device__ __forceinline__ int i8_acc_row(int lane, int e) { return (lane >> 4) * 8 + e; }

__device__ __forceinline__ void i8_store_acc(const floatx8 &acc, const float *__restrict__ ws,
                                             __bf16 *__restrict__ c, int n0, int m0, int M, int N,
                                             long ldc, int lane) {
  const int col = n0 + (lane & 15);
  if (col >= N) return;
  const float s = ws[col];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int row = m0 + i8_acc_row(lane, e);
    if (row < M) c[(long)row * ldc + col] = (__bf16)(acc[e] * s);
  }
}

// int8 rne quant of 16 fp32 values with scale s (s == 0 -> 0), packed 4 a word.
__device__ __forceinline__ uint4_t i8_pack16(const float *v, float s) {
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

// A: QA false = int8 codes [M, K] + As [M, K/128]; QA true = bf16 [M, K] (rotated) quantized in staging.
template <int BM, int BN, int BK, int NW, bool QA>
__device__ __forceinline__ void i8_gemm_impl(const void *__restrict__ Av,
                                             const unsigned char *__restrict__ W,
                                             const float *__restrict__ As,
                                             const float *__restrict__ Ws,
                                             __bf16 *__restrict__ C, int M, int N, int K, long LDC) {
  constexpr int NT = NW * 32;
  constexpr int NFRAG = BN / 16;
  constexpr int KSTEP = BK / 16;
  constexpr int MYF = NFRAG / NW;
  constexpr int ACH = BM * BK / 16 / NT;
  constexpr int LDA = BK + 8;
  static_assert(ACH == 1 && BK == 128 && NT == 128, "one 16-element chunk a thread, 8 a group");
  // Double-buffer sA (4,352 B LDS) so each 128-K tile needs only 1 LDS-only fence (cutting 32 full
  // __syncthreads() to 16 LDS-only barriers) and stream weights non-temporally (stops 254 MB lm_head
  // from thrashing the 64 MiB Infinity Cache).
  __shared__ unsigned char sA[2][BM * LDA];
  __shared__ float sAs[2][BM];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int n0 = blockIdx.x * BN;
  const int m0 = (int)blockIdx.y * BM;
  if (m0 >= M) return;
  const int ktiles = K / BK;

  floatx8 acc[MYF];
#pragma unroll
  for (int i = 0; i < MYF; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[i][e] = 0.f;

  const unsigned char *bbase = W + ((long)(n0 / 16) + wave) * (long)K * 16
                               + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  typedef uint2_t bfrag_t[MYF][KSTEP];
  bfrag_t b0, b1;
  uint4_t alo, ahi;
  float asn = 0.f;
  const int off = tid * 16;
  const int ar = off / BK, acol = off % BK;
  const int arc = (m0 + ar) < M ? (m0 + ar) : M - 1;
  auto fetch_b = [&](bfrag_t &dst, int kt) {
#pragma unroll
    for (int i = 0; i < MYF; ++i)
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks)
        dst[i][ks] = __builtin_nontemporal_load(
            (const uint2_t *)(bbase + (long)i * NW * K * 16 + ((long)kt * KSTEP + ks) * 256));
  };
  auto fetch_a = [&](int kt) {
    if (QA) {
      const __bf16 *p = (const __bf16 *)Av + (long)arc * K + kt * BK + acol;
      alo = *(const uint4_t *)p;
      ahi = *(const uint4_t *)(p + 8);
    } else {
      alo = *(const uint4_t *)((const unsigned char *)Av + (long)arc * K + kt * BK + acol);
      if ((tid & 7) == 0) asn = As[(long)arc * (K / BK) + kt];
    }
  };
  auto step = [&](int kt, bfrag_t &cur, bfrag_t &nxt) {
    const int buf = kt & 1;
    if (QA) {
      typedef __bf16 bf16x8v __attribute__((ext_vector_type(8)));
      bf16x8v xa, xb;
      __builtin_memcpy(&xa, &alo, 16);
      __builtin_memcpy(&xb, &ahi, 16);
      float ob[16];
      float a = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        ob[e] = (float)xa[e];
        ob[8 + e] = (float)xb[e];
      }
#pragma unroll
      for (int e = 0; e < 16; ++e) a = fmaxf(a, fabsf(ob[e]));
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) a = fmaxf(a, __shfl_xor(a, d, 32));
      const float sc = a / 127.f;
      *(uint4_t *)(&sA[buf][ar * LDA + acol]) = i8_pack16(ob, sc);
      if ((tid & 7) == 0) sAs[buf][ar] = sc;
    } else {
      *(uint4_t *)(&sA[buf][ar * LDA + acol]) = alo;
      if ((tid & 7) == 0) sAs[buf][ar] = asn;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    if (kt + 1 < ktiles) {
      fetch_b(nxt, kt + 1);
      fetch_a(kt + 1);
    }
    intx8 tile[MYF];
#pragma unroll
    for (int i = 0; i < MYF; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) tile[i][e] = 0;
#pragma unroll
    for (int i = 0; i < MYF; ++i)
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks) {
        const uint2_t av =
            *(const uint2_t *)(&sA[buf][(lane & 15) * LDA + ks * 16 + (lane >> 4) * 8]);
        tile[i] = i8_wmma(av, cur[i][ks], tile[i]);
      }
#pragma unroll
    for (int i = 0; i < MYF; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = m0 + i8_acc_row(lane, e);
        const float as = row < M ? sAs[buf][i8_acc_row(lane, e)] : 0.f;
        acc[i][e] = __builtin_fmaf((float)tile[i][e], as, acc[i][e]);
      }
  };

  fetch_b(b0, 0);
  fetch_a(0);
  int kt = 0;
  for (; kt + 1 < ktiles; kt += 2) {
    step(kt, b0, b1);
    step(kt + 1, b1, b0);
  }
  if (kt < ktiles) step(kt, b0, b1);

#pragma unroll
  for (int i = 0; i < MYF; ++i)
    i8_store_acc(acc[i], Ws, C, n0 + (wave + i * NW) * 16, m0, M, N, LDC, lane);
}

#if I8R_HB == 2048
extern "C" __global__ __launch_bounds__(I8_NT) void fn_t8i_a8w8_bs128_ldc(
    const unsigned char *__restrict__ a, const unsigned char *__restrict__ w,
    const float *__restrict__ as, const float *__restrict__ ws, __bf16 *__restrict__ c,
    int m, int n, int k, int ldc) {
  i8_gemm_impl<I8_BM, 128, I8_BK, I8_NW, false>(a, w, as, ws, c, m, n, k, (long)ldc);
}

extern "C" __global__ __launch_bounds__(I8_NT) void fn111i_t8_a8w8_n64_ldc(
    const unsigned char *__restrict__ a, const unsigned char *__restrict__ w,
    const float *__restrict__ as, const float *__restrict__ ws, __bf16 *__restrict__ c,
    int m, int n, int k, int ldc) {
  i8_gemm_impl<I8_BM, 64, I8_BK, I8_NW, false>(a, w, as, ws, c, m, n, k, (long)ldc);
}

extern "C" __global__ __launch_bounds__(I8_NT) void fn86i_t8_q8w8_n64_ldc(
    const __bf16 *__restrict__ a, const unsigned char *__restrict__ w,
    const float *__restrict__ ws, __bf16 *__restrict__ c, int m, int n, int k, int ldc) {
  i8_gemm_impl<I8_BM, 64, I8_BK, I8_NW, true>(a, w, nullptr, ws, c, m, n, k, (long)ldc);
}
#endif

// ============================================================ the rotation producer
// Thread t holds row elements j = t * 8 + e (e 0..7): k-bits 0..2 in the thread, bits 3..7 = lane bits
// 0..4 (shfl_xor), bits 8..10 = wave bits 0..2 (LDS). Stage b pairs (j, j ^ 2^b): the lower index
// keeps a + b, the upper a - b (H[i, j] = (-1)^popcount(i & j), x @ H).
__device__ __forceinline__ void i8_fwht2048(float v[8], float *lds) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
#pragma unroll
  for (int b = 0; b < 3; ++b) {
    const int h = 1 << b;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      if (!(e & h)) {
        const float x = v[e], y = v[e + h];
        v[e] = x + y;
        v[e + h] = x - y;
      }
  }
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const int h = 1 << b;
    const bool up = lane & h;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float o = __shfl_xor(v[e], h, 32);
      v[e] = up ? o - v[e] : v[e] + o;
    }
  }
#pragma unroll
  for (int b = 0; b < 3; ++b) {
    const int h = 1 << b;
    const bool up = wave & h;
#pragma unroll
    for (int e = 0; e < 8; ++e) lds[tid * 8 + e] = v[e];
    __syncthreads();
    const int pt = tid ^ (h << 5);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float o = lds[pt * 8 + e];
      v[e] = up ? o - v[e] : v[e] + o;
    }
    __syncthreads();
  }
}

#if I8R_HB == 128
// I8-TRUNK-B6: the had_128 producer quant (grid (K / 2048, M), block 256, the g2048 form's arguments): each
// 16-lane half wave rotates + quantizes its own 128 block in registers (i8r::rot8_b128), no LDS.
extern "C" __global__ __launch_bounds__(256) void fn_i8r_rot_q8_b128(
    const __bf16 *__restrict__ x, const float *__restrict__ signs, signed char *__restrict__ q,
    float *__restrict__ qs, __bf16 *__restrict__ xr, int K) {
  const long row = blockIdx.y;
  const int kb = blockIdx.x * 2048 + threadIdx.x * 8;
  union { uint4 u4; __bf16 h[8]; } vx;
  vx.u4 = *reinterpret_cast<const uint4 *>(x + row * K + kb);
  const float4 s0 = *reinterpret_cast<const float4 *>(signs + kb);
  const float4 s1 = *reinterpret_cast<const float4 *>(signs + kb + 4);
  float v[8] = {
    (float)vx.h[0] * s0.x, (float)vx.h[1] * s0.y, (float)vx.h[2] * s0.z, (float)vx.h[3] * s0.w,
    (float)vx.h[4] * s1.x, (float)vx.h[5] * s1.y, (float)vx.h[6] * s1.z, (float)vx.h[7] * s1.w,
  };
  i8r::rot8_b128(v, q + row * K + kb, qs + row * (K / 128) + kb / 128);
  (void)xr;
}
#else
extern "C" __global__ __launch_bounds__(256) void fn_i8r_rot_q8_g2048(
    const __bf16 *__restrict__ x, const float *__restrict__ signs, signed char *__restrict__ q,
    float *__restrict__ qs, __bf16 *__restrict__ xr, int K) {
  __shared__ float lds[2048];
  const int tid = threadIdx.x, lane = tid & 31;
  const long row = blockIdx.y;
  const int kb = blockIdx.x * 2048 + tid * 8;
  float v[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) v[e] = (float)x[row * K + kb + e] * signs[kb + e];
  i8_fwht2048(v, lds);
#pragma unroll
  for (int e = 0; e < 8; ++e) v[e] *= 0.02209708691207961f;
  if (xr) {
#pragma unroll
    for (int e = 0; e < 8; ++e) xr[row * K + kb + e] = (__bf16)v[e];
  }
  // a 128 group = 16 threads (half a wave)
  float a = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) a = fmaxf(a, fabsf(v[e]));
#pragma unroll
  for (int d = 1; d < 16; d <<= 1) a = fmaxf(a, __shfl_xor(a, d, 32));
  const float s = a / 127.f;
  unsigned int w0 = 0, w1 = 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float c = s > 0.f ? rintf(v[e] / s) : 0.f;
    c = fminf(fmaxf(c, -127.f), 127.f);
    const unsigned int b = ((unsigned int)((int)c) & 0xffu) << ((e & 3) * 8);
    if (e < 4) w0 |= b; else w1 |= b;
  }
  *(uint2_t *)(q + row * K + kb) = uint2_t{w0, w1};
  if ((lane & 15) == 0) qs[row * (K / 128) + kb / 128] = s;
}
#endif

// ============================================================ I8-TRUNK-B3: the rotation in the consumer
// The rotated int8 trunk with NO standalone rotation launch: the GEMM's own workgroup rotates +
// quantizes the UNROTATED bf16 rows of its 16-row tile into LDS (rows [m0, min(m0 + MR, M)), K =
// 2,048 = one H block; 128 threads, thread t holds j = t * 16 + e: k-bits 0..3 in the thread, 4..8 =
// lane bits (shfl_xor), 9..10 = wave bits (LDS)), then runs the iu8 chain from LDS. Every element's
// arithmetic is `fn_i8r_rot_q8_g2048` + `fn111i_t8_a8w8_n64_ldc`'s: x * signs (exact, signs +-1),
// stages k-bit 0..10 in order (the lower index a + b, the upper a - b, fp32), x 2048^-1/2, the 1 x 128
// group scale amax / 127 (a real division), rne codes clamped to +-127, then per 128-K tile 8 iu8
// WMMAs from a zero i32 tile and acc = fma(f32(tile), as, acc), bf16(acc * ws[col]) at the store.
// The weight ring (FN141's form: PF tiles in flight, issued BEFORE the rotation so its latency hides
// the prologue) changes no order. MR = the rows the tile stages (1 / 4 / 8 / 16: the LDS a variant takes).
//   fn111i_t8_rq8w8_n64_m<MR>_ldc     the out / o projection (grid N / 64 x ceil(M / 16))
//   fn164i_far_rq8w8_n64_m<MR>_h2048  the same + FN164's mixer-out exchange (FarArgs, the parent's
//                                     text: the stored bf16 words pushed, flagged, summed by vadd)
//   fn86i_t8_rq8w8_sfx_m<MR>_ldc      the merged in-projection: workgroups x < nbx8 the iu8 prefix
//                                     (above, ldc), the rest family 4's bf16 suffix part on the
//                                     UNROTATED row (`fn86_bgemm_m16_ldc_part`, line for line)
//   THE BYTE LAW: == i8tb_ref.py rot_fwht + q8g + gemm_ref (tools/capture/i8tb/i8tb_gate.py `b3`).
#define I8R_K 2048
#define I8R_LDQ (I8R_K + 8)
#define I8R_PF 4

// I8-TRUNK-B5: B3's butterflies moved (i8r_rot.h's B5 note): DPP16 / permlanex16 lane exchanges, bits 9..10 in
// ONE LDS exchange behind LDS-only barriers (the weight ring stays in flight through the rotation).
// B5 timing variants (card probe `tools/capture/i8tb/b5time.py`; the shipped build takes the defaults):
//   I8R_DPP lane exchanges on DPP (1) or ds_bpermute (0, the shipped: DPP measured slower at M 1); I8R_LDS1 one LDS exchange (1) or B3's two stages (0);
//   I8R_SYNC __syncthreads() (1) or LDS-only barriers (0); I8R_PRE rows + signs before the ring (1) or after (0).
#ifndef I8R_DPP
#define I8R_DPP 0  // measured: DPP costs the M 1 sfx +0.7 us (b5time t1), ds_bpermute stays
#endif
#ifndef I8R_LDS1
#define I8R_LDS1 1
#endif
#ifndef I8R_SYNC
#define I8R_SYNC 0
#endif
#ifndef I8R_PRE
#define I8R_PRE 1
#endif
__device__ __forceinline__ void i8r_bar() {
#if I8R_SYNC
  __syncthreads();
#else
  i8r::lds_bar();
#endif
}
__device__ __forceinline__ float i8r_x(float v, int h) {
#if I8R_DPP
  return i8r::dxor(v, h);
#else
  return __shfl_xor(v, h, 32);
#endif
}
__device__ __forceinline__ void i8_fwht2048_t128(float v[16], float *lds) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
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
  for (int b = 0; b < 5; ++b) {
    const int h = 1 << b;
    const bool up = lane & h;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const float o = i8r_x(v[e], h);
      v[e] = up ? o - v[e] : v[e] + o;
    }
  }
#if I8R_LDS1
  i8r_bar();  // a previous row's readers are done with lds
#pragma unroll
  for (int e = 0; e < 16; e += 4) *(float4 *)(lds + tid * 16 + e) = float4{v[e], v[e + 1], v[e + 2], v[e + 3]};
  i8r_bar();
#pragma unroll
  for (int e4 = 0; e4 < 4; ++e4) {
    float u[4][4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float4 t = *(const float4 *)(lds + (lane + w * 32) * 16 + e4 * 4);
      u[w][0] = t.x; u[w][1] = t.y; u[w][2] = t.z; u[w][3] = t.w;
    }
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int h = 1 << b;
#pragma unroll
      for (int w = 0; w < 4; ++w)
        if (!(w & h)) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float lo = u[w][e], hi = u[w + h][e];
            u[w][e] = lo + hi;
            u[w + h][e] = lo - hi;
          }
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float r = u[0][e];
#pragma unroll
      for (int w = 1; w < 4; ++w) r = wave == w ? u[w][e] : r;
      v[e4 * 4 + e] = r;
    }
  }
#else
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int h = 1 << b;
    const bool up = wave & h;
#pragma unroll
    for (int e = 0; e < 16; ++e) lds[tid * 16 + e] = v[e];
    i8r_bar();
    const int pt = tid ^ (h << 5);
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const float o = lds[pt * 16 + e];
      v[e] = up ? o - v[e] : v[e] + o;
    }
    i8r_bar();
  }
#endif
}

#if I8R_HB == 128
// I8-TRUNK-B6: the had_128 block in the rq8 layout (thread t holds j = t * 16 + e; a 128 block = 8 lanes):
// k-bits 0..3 in the thread, 4..6 = lane bits 0..2 (i8r_x); the same stage law, no LDS, no barrier.
__device__ __forceinline__ void i8_fwht128_t16(float v[16]) {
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
      const float o = i8r_x(v[e], h);
      v[e] = up ? o - v[e] : v[e] + o;
    }
  }
}
#endif

// rows [m0, min(m0 + MR, M)) of a [M, 2048] bf16 -> sq [MR][I8R_LDQ] int8 + ss [MR][16] f32
// I8-TRUNK-B5: the signs and the first PRE rows arrive in registers loaded BEFORE the weight ring (the
// caller's `I8rPre`), so waiting for them does not drain the ring; rows past PRE load here. Same ops.
typedef __bf16 bf16x8v __attribute__((ext_vector_type(8)));
template <int MR>
struct I8rPre {
  static constexpr int PRE = MR < 8 ? MR : 8;
  float4 sg[4];
  bf16x8v xa[PRE], xb[PRE];
  __device__ __forceinline__ void load(const __bf16 *__restrict__ a, const float *__restrict__ sgp, int m0,
                                       int M) {
    const int j0 = threadIdx.x * 16;
#pragma unroll
    for (int e = 0; e < 4; ++e) sg[e] = *(const float4 *)(sgp + j0 + e * 4);
#pragma unroll
    for (int r = 0; r < PRE; ++r) {
      const __bf16 *p = a + (long)min(m0 + r, M - 1) * I8R_K + j0;
      xa[r] = *(const bf16x8v *)p;
      xb[r] = *(const bf16x8v *)(p + 8);
    }
  }
};
// rows [m0, min(m0 + MR, M)) of a [M, 2048] bf16 -> sq [MR][I8R_LDQ] int8 + ss [MR][16] f32
template <int MR>
__device__ __forceinline__ void i8r_stage_rows(const __bf16 *__restrict__ a, const I8rPre<MR> &pre,
                                               int m0, int M, unsigned char *sq, float *ss, float *lds) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int j0 = tid * 16;
  const int nr = min(MR, M - m0);
  auto row = [&](int r, const bf16x8v &xa, const bf16x8v &xb) {
    float v[16];
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
      const float4 s4 = pre.sg[e >> 2];
      v[e] = (float)(e < 8 ? xa[e] : xb[e - 8]) * s4.x;
      v[e + 1] = (float)(e < 8 ? xa[e + 1] : xb[e - 7]) * s4.y;
      v[e + 2] = (float)(e < 8 ? xa[e + 2] : xb[e - 6]) * s4.z;
      v[e + 3] = (float)(e < 8 ? xa[e + 3] : xb[e - 5]) * s4.w;
    }
#if I8R_HB == 128
    i8_fwht128_t16(v);
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] *= 0.08838834764831845f;
    (void)lds;
#else
    i8_fwht2048_t128(v, lds);
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] *= 0.02209708691207961f;
#endif
    float am = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(v[e]));
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) am = fmaxf(am, i8r_x(am, d));
    const float s = am / 127.f;
    *(uint4_t *)(sq + r * I8R_LDQ + j0) = i8_pack16(v, s);
    if ((lane & 7) == 0) ss[r * 16 + (j0 >> 7)] = s;
  };
#pragma unroll
  for (int r = 0; r < I8rPre<MR>::PRE; ++r)
    if (r < nr) row(r, pre.xa[r], pre.xb[r]);
#pragma unroll 1
  for (int r = I8rPre<MR>::PRE; r < nr; ++r) {
    const __bf16 *p = a + (long)(m0 + r) * I8R_K + j0;
    row(r, *(const bf16x8v *)p, *(const bf16x8v *)(p + 8));
  }
}

// ---- FN164's exchange (flashnext_t8far_h2048.hip's text: FarArgs, rel / acq, vadd, begin, exchange)
struct FarArgs {
  int4 *peer;
  const int4 *my;
  unsigned *pflags;
  unsigned *mflags;
  unsigned *ctr;
  int4 *red;
  unsigned *diag;
  unsigned long long *stamp;
  int stride16;
  int pad;
};
__device__ __forceinline__ void i8far_rel(unsigned *p, unsigned v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned i8far_acq(const unsigned *p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ int4 i8far_vadd(const int4 &a, const int4 &b) {
  int4 r;
  const __hip_bfloat16 *pa = reinterpret_cast<const __hip_bfloat16 *>(&a);
  const __hip_bfloat16 *pb = reinterpret_cast<const __hip_bfloat16 *>(&b);
  __hip_bfloat16 *pr = reinterpret_cast<__hip_bfloat16 *>(&r);
#pragma unroll
  for (int j = 0; j < 8; ++j) pr[j] = (__hip_bfloat16)((float)pa[j] + (float)pb[j]);
  return r;
}
__device__ __forceinline__ void i8far_begin(const FarArgs &fa, unsigned &s_sh) {
  if (threadIdx.x == 0) {
    const unsigned s = fa.ctr[blockIdx.x] + 1u;
    fa.ctr[blockIdx.x] = s;
    s_sh = s;
  }
}
template <int BM, int NT>
__device__ __forceinline__ void i8far_exchange(const __bf16 *sp, const int m0, const int M,
                                               const FarArgs &fa, const unsigned &s_sh) {
  constexpr int W16 = 2048 / 8;
  constexpr int NI = (BM * 8 + NT - 1) / NT;
  __syncthreads();
  const unsigned s = s_sh;
  const int wg = (int)blockIdx.x;
  const int items = min(BM, M - m0) * 8;
  const int slot = (int)(s & 1u);
  int4 *ps = fa.peer + (size_t)slot * fa.stride16;
  const int4 *ms = fa.my + (size_t)slot * fa.stride16;
  const int4 *s16 = reinterpret_cast<const int4 *>(sp);
  int4 o[NI];
#pragma unroll
  for (int j = 0; j < NI; ++j) {
    const int i = (int)threadIdx.x + j * NT;
    if (i < items) {
      const int k = (m0 + (i >> 3)) * W16 + wg * 8 + (i & 7);
      o[j] = s16[i];
      ps[k] = o[j];
    }
  }
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    i8far_rel(&fa.pflags[wg], s);
    const unsigned long long t0 = wall_clock64();
    while (i8far_acq(&fa.mflags[wg]) < s) {
      if (wall_clock64() - t0 > 4000000000ull) { atomicAdd(&fa.diag[0], 1u); __builtin_trap(); }
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < NI; ++j) {
    const int i = (int)threadIdx.x + j * NT;
    if (i < items) {
      const int k = (m0 + (i >> 3)) * W16 + wg * 8 + (i & 7);
      fa.red[k] = i8far_vadd(o[j], ms[k]);
    }
  }
}

// The rotated iu8 GEMM at BN 64 (one fragment a wave), A rotated + quantized in the prologue.
template <int MR, bool FAR>
__device__ __forceinline__ void i8r_gemm_n64(const __bf16 *__restrict__ A,
                                             const float *__restrict__ sg,
                                             const unsigned char *__restrict__ W,
                                             const float *__restrict__ Ws,
                                             __bf16 *__restrict__ C, int M, int N, long LDC,
                                             const FarArgs *fa, int bx, int by) {
  constexpr int BM = 16, BN = 64, NT = 128, KSTEP = 8, KT = I8R_K / 128, PF = I8R_PF;
  static_assert(KT % PF == 0, "the ring divides K");
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int n0 = bx * BN;
  const int m0 = by * BM;
  if (m0 >= M) return;
  __shared__ unsigned far_s;
  if (FAR) i8far_begin(*fa, far_s);
  const unsigned char *bbase = W + ((long)(n0 / 16) + wave) * (long)I8R_K * 16
                               + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  const int wcol = n0 + wave * 16 + (lane & 15);
  const float wsv = Ws[min(wcol, N - 1)];
  floatx8 acc;
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] = 0.f;

#if I8R_HB == 128
  if constexpr (MR == 16) {
    // 2-block ring (`4,480 B` LDS vs `35,972 B` -> 4x occupancy on 16-row decode/verify) with NT
    // weight loads and aliased `far_p`. Bit-exact to full-row `i8r_stage_rows` + `i8_wmma` chain.
    constexpr int BK = 128, LDA = BK + 8;
    __shared__ union {
      struct {
        unsigned char sA[2][BM * LDA];
        float sAs[2][BM];
      } r;
      __bf16 far_p[BM * BN];
    } u;
    const int nr = min(MR, M - m0);
    const int sr = tid >> 3, sc8 = tid & 7;
    const bool slive = sr < nr;
    const int srow = m0 + (slive ? sr : 0);
    bf16x8v xa, xb;
    float4 sgv[4];
    auto fetch_a = [&](int kt) {
      const int j0 = kt * BK + sc8 * 16;
      const __bf16 *p = A + (long)srow * I8R_K + j0;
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
      i8_fwht128_t16(v);
#pragma unroll
      for (int e = 0; e < 16; ++e) v[e] *= 0.08838834764831845f;
      float am = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(v[e]));
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) am = fmaxf(am, i8r_x(am, d));
      const float s = am / 127.f;
      *(uint4_t *)(&u.r.sA[buf][sr * LDA + sc8 * 16]) = i8_pack16(v, s);
      if (sc8 == 0) u.r.sAs[buf][sr] = s;
    };
    uint2_t b0[KSTEP], b1[KSTEP];
    auto fetch_b = [&](uint2_t (&dst)[KSTEP], int kt) {
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks)
        dst[ks] = __builtin_nontemporal_load((const uint2_t *)(bbase + ((long)kt * KSTEP + ks) * 256));
    };
    fetch_a(0);
    fetch_b(b0, 0);
    put_a(0);
    i8r_bar();
    const int ar = lane & 15, kh = (lane >> 4) * 8;
    for (int kt = 0; kt < KT; ++kt) {
      const int buf = kt & 1;
      const bool more = kt + 1 < KT;
      if (more) {
        fetch_a(kt + 1);
        if (buf == 0) fetch_b(b1, kt + 1);
        else fetch_b(b0, kt + 1);
      }
      intx8 tile = {0, 0, 0, 0, 0, 0, 0, 0};
      const unsigned char *ap = &u.r.sA[buf][ar * LDA + kh];
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks)
        tile = i8_wmma(*(const uint2_t *)(ap + ks * 16), (buf == 0) ? b0[ks] : b1[ks], tile);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rr = i8_acc_row(lane, e);
        const float as = (rr < nr) ? u.r.sAs[buf][rr] : 0.f;
        acc[e] = __builtin_fmaf((float)tile[e], as, acc[e]);
      }
      if (more) {
        put_a(buf ^ 1);
        i8r_bar();
      }
    }
    if (wcol < N) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = m0 + i8_acc_row(lane, e);
        if (row < M) C[(long)row * LDC + wcol] = (__bf16)(acc[e] * wsv);
      }
    }
    if (FAR) {
      i8r_bar();
      const float s = wsv;
#pragma unroll
      for (int e = 0; e < 8; ++e)
        u.far_p[i8_acc_row(lane, e) * BN + wave * 16 + (lane & 15)] = (__bf16)(acc[e] * s);
      i8far_exchange<BM, NT>(u.far_p, m0, M, *fa, far_s);
    }
    return;
  }
#endif

  __shared__ union {
    struct {
      unsigned char sq[MR * I8R_LDQ];
      float ss[MR * 16];
#if I8R_HB != 128
      float lds[I8R_K];
#endif
    } s;
    __bf16 far_p[BM * BN];
  } sh;
  I8rPre<MR> pre;
#if I8R_PRE
  pre.load(A, sg, m0, M);
#endif
  uint2_t rb[PF][KSTEP];
  auto fetch = [&](int p, int kt) {
#pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks)
      rb[p][ks] = __builtin_nontemporal_load((const uint2_t *)(bbase + ((long)kt * KSTEP + ks) * 256));
  };
#pragma unroll
  for (int p = 0; p < PF; ++p) fetch(p, p);
#if !I8R_PRE
  pre.load(A, sg, m0, M);
#endif
#if I8R_HB != 128
  i8r_stage_rows<MR>(A, pre, m0, M, sh.s.sq, sh.s.ss, sh.s.lds);
#else
  i8r_stage_rows<MR>(A, pre, m0, M, sh.s.sq, sh.s.ss, nullptr);
#endif
  i8r_bar();
  const int ar = min(lane & 15, MR - 1);
  const unsigned char *arow = sh.s.sq + ar * I8R_LDQ + (lane >> 4) * 8;
#pragma unroll 1
  for (int kt0 = 0; kt0 < KT; kt0 += PF) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      const int kt = kt0 + p;
      intx8 tile;
#pragma unroll
      for (int e = 0; e < 8; ++e) tile[e] = 0;
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks)
        tile = i8_wmma(*(const uint2_t *)(arow + kt * 128 + ks * 16), rb[p][ks], tile);
      fetch(p, min(kt + PF, KT - 1));
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rr = i8_acc_row(lane, e);
        const float as = (m0 + rr < M && rr < MR) ? sh.s.ss[rr * 16 + kt] : 0.f;
        acc[e] = __builtin_fmaf((float)tile[e], as, acc[e]);
      }
    }
  }
  if (wcol < N) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row = m0 + i8_acc_row(lane, e);
      if (row < M) C[(long)row * LDC + wcol] = (__bf16)(acc[e] * wsv);
    }
  }
  if (FAR) {
    i8r_bar();
    const float s = wsv;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      sh.far_p[i8_acc_row(lane, e) * BN + wave * 16 + (lane & 15)] = (__bf16)(acc[e] * s);
    i8far_exchange<BM, NT>(sh.far_p, m0, M, *fa, far_s);
  }
}

#if I8R_HB == 128
#define I8R_NM_OUT(MR) fn111i_t8_rq8bw8_n64_m##MR##_ldc
#define I8R_NM_FAR(MR) fn164i_far_rq8bw8_n64_m##MR##_h2048
#define I8R_NM_SFX(MR) fn86i_t8_rq8bw8_sfx_m##MR##_ldc
#else
#define I8R_NM_OUT(MR) fn111i_t8_rq8w8_n64_m##MR##_ldc
#define I8R_NM_FAR(MR) fn164i_far_rq8w8_n64_m##MR##_h2048
#define I8R_NM_SFX(MR) fn86i_t8_rq8w8_sfx_m##MR##_ldc
#endif
#define I8R_N64(MR)                                                                              \
  extern "C" __global__ __launch_bounds__(128) void I8R_NM_OUT(MR)(                              \
      const __bf16 *__restrict__ a, const float *__restrict__ sg,                                \
      const unsigned char *__restrict__ w, const float *__restrict__ ws, __bf16 *__restrict__ c, \
      int m, int n, int k, int ldc) {                                                            \
    (void)k;                                                                                     \
    i8r_gemm_n64<MR, false>(a, sg, w, ws, c, m, n, (long)ldc, nullptr, blockIdx.x, blockIdx.y);  \
  }                                                                                              \
  extern "C" __global__ __launch_bounds__(128) void I8R_NM_FAR(MR)(                              \
      const __bf16 *__restrict__ a, const float *__restrict__ sg,                                \
      const unsigned char *__restrict__ w, const float *__restrict__ ws, __bf16 *__restrict__ c, \
      int m, int n, int k, int ldc, FarArgs fa) {                                                \
    (void)k;                                                                                     \
    i8r_gemm_n64<MR, true>(a, sg, w, ws, c, m, n, (long)ldc, &fa, blockIdx.x, blockIdx.y);       \
  }
I8R_N64(1)
I8R_N64(4)
I8R_N64(8)
I8R_N64(16)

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

#define I8R_SFX(MR)                                                                              \
  extern "C" __global__ __launch_bounds__(128) void I8R_NM_SFX(MR)(                              \
      const __bf16 *__restrict__ a, const float *__restrict__ sg,                                \
      const unsigned char *__restrict__ w8, const float *__restrict__ ws8,                       \
      __bf16 *__restrict__ c, int m, int n8, int k, int ldc, int nbx8,                           \
      const __bf16 *__restrict__ w16, __bf16 *__restrict__ cs, int ns) {                         \
    const int bx = (int)blockIdx.x, by = (int)blockIdx.y;                                        \
    if (bx < nbx8) {                                                                             \
      i8r_gemm_n64<MR, false>(a, sg, w8, ws8, c, m, n8, (long)ldc, nullptr, bx, by);             \
      return;                                                                                    \
    }                                                                                            \
    fn86_bgemm_m16_ldc_part(a, w16, cs, m, ns, k, ldc, bx - nbx8, by);                           \
  }
I8R_SFX(1)
I8R_SFX(4)
I8R_SFX(8)
I8R_SFX(16)

// ============================================================ I8-TRUNK-B4: the rotated row from the producer
// The out / o projection's input arrives ROTATED + QUANTIZED (int8 codes [M, 2048] + f32 1 x 128 scales
// [M, 16]) from its producer (family 5 / 7's twins: `fn86i_gdn_fused_update_nr8_fc_*`,
// `fn_attnfuse_combine_gate_r8_h256`, i8r_rot.h), so NO workgroup rotates: B3's n64 body with its A
// fragments read straight from the codes (in the same 4-tile ring as the weights, rows past M clamped to
// M - 1 and their scale 0) and the 16 x 16 scales staged in LDS. The same iu8 chain (a zero i32 tile a
// 128-K, acc = fma(f32(tile), as, acc), bf16(acc * ws[col])), so the bytes are B3's on the same codes.
//   fn111i_t8_p8w8_n64_ldc       (a, as, w, ws, c, m, n, k, ldc)       grid N / 64 x ceil(M / 16)
//   fn164i_far_p8w8_n64_h2048    the same + FN164's mixer-out exchange (FarArgs)
//   THE BYTE LAW: == i8tb_ref.py gemm_ref (tools/capture/i8tb/i8tb_gate.py `b4`).
#ifndef I8P_FAST
#define I8P_FAST 1
#endif
template <bool FAR>
__device__ __forceinline__ void i8p_gemm_n64(const unsigned char *__restrict__ A,
                                             const float *__restrict__ As,
                                             const unsigned char *__restrict__ W,
                                             const float *__restrict__ Ws,
                                             __bf16 *__restrict__ C, int M, int N, long LDC,
                                             const FarArgs *fa) {
  constexpr int BM = 16, BN = 64, NT = 128, KSTEP = 8, KT = I8R_K / 128, PF = I8R_PF;
  static_assert(KT % PF == 0, "the ring divides K");
  __shared__ float ss[BM * 16];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int n0 = (int)blockIdx.x * BN;
  const int m0 = (int)blockIdx.y * BM;
  if (m0 >= M) return;
  __shared__ unsigned far_s;
  if (FAR) i8far_begin(*fa, far_s);
  const unsigned char *bbase = W + ((long)(n0 / 16) + wave) * (long)I8R_K * 16
                               + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  const int ar = min(m0 + (lane & 15), M - 1);
  const unsigned char *abase = A + (long)ar * I8R_K + (lane >> 4) * 8;
#if I8P_FAST
  // I8-TRUNK-B5: the act scales and this lane's weight scale load BEFORE the ring, into registers at
  // clamped addresses (FN141's order: their wait must not drain the ring); stored to LDS after the
  // ring is issued and published with an LDS-only barrier (a __syncthreads() is a release fence =
  // s_wait_loadcnt 0 on gfx12: it drained the whole 4-tile ring before the first WMMA). Same values.
  constexpr int SV = BM * 16 / NT;
  float sv[SV];
#pragma unroll
  for (int j = 0; j < SV; ++j) {
    const int i = tid + j * NT;
    sv[j] = As[(long)min(m0 + (i >> 4), M - 1) * 16 + (i & 15)];
  }
  const int wcol = n0 + wave * 16 + (lane & 15);
  const float wsv = Ws[min(wcol, N - 1)];
#endif
  uint2_t rb[PF][KSTEP], ra[PF][KSTEP];
  auto fetch = [&](int p, int kt) {
#pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks) {
      rb[p][ks] = __builtin_nontemporal_load((const uint2_t *)(bbase + ((long)kt * KSTEP + ks) * 256));
      ra[p][ks] = *(const uint2_t *)(abase + kt * 128 + ks * 16);
    }
  };
#pragma unroll
  for (int p = 0; p < PF; ++p) fetch(p, p);
#if I8P_FAST
#pragma unroll
  for (int j = 0; j < SV; ++j) {
    const int i = tid + j * NT;
    ss[i] = m0 + (i >> 4) < M ? sv[j] : 0.f;
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
#pragma unroll
  for (int i = tid; i < BM * 16; i += NT) {
    const int r = m0 + (i >> 4);
    ss[i] = r < M ? As[(long)r * 16 + (i & 15)] : 0.f;
  }
  __syncthreads();
#endif
  floatx8 acc;
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] = 0.f;
#pragma unroll 1
  for (int kt0 = 0; kt0 < KT; kt0 += PF) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      const int kt = kt0 + p;
      intx8 tile;
#pragma unroll
      for (int e = 0; e < 8; ++e) tile[e] = 0;
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks) tile = i8_wmma(ra[p][ks], rb[p][ks], tile);
      fetch(p, min(kt + PF, KT - 1));
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        acc[e] = __builtin_fmaf((float)tile[e], ss[i8_acc_row(lane, e) * 16 + kt], acc[e]);
    }
  }
#if I8P_FAST
  if constexpr (!FAR) {
    if (wcol < N) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = m0 + i8_acc_row(lane, e);
        if (row < M) C[(long)row * LDC + wcol] = (__bf16)(acc[e] * wsv);
      }
    }
  }
#else
  if constexpr (!FAR) {
    i8_store_acc(acc, Ws, C, n0 + wave * 16, m0, M, N, LDC, lane);
  }
#endif
  if (FAR) {
    __shared__ __bf16 far_p[BM * BN];
#if I8P_FAST
    const float s = wsv;
#else
    const int col = n0 + wave * 16 + (lane & 15);
    const float s = Ws[min(col, N - 1)];
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e)
      far_p[i8_acc_row(lane, e) * BN + wave * 16 + (lane & 15)] = (__bf16)(acc[e] * s);
    i8far_exchange<BM, NT>(far_p, m0, M, *fa, far_s);
  }
}

#if I8R_HB == 2048
extern "C" __global__ __launch_bounds__(128) void fn111i_t8_p8w8_n64_ldc(
    const unsigned char *__restrict__ a, const float *__restrict__ as,
    const unsigned char *__restrict__ w, const float *__restrict__ ws, __bf16 *__restrict__ c, int m,
    int n, int k, int ldc) {
  (void)k;
  i8p_gemm_n64<false>(a, as, w, ws, c, m, n, (long)ldc, nullptr);
}
extern "C" __global__ __launch_bounds__(128) void fn164i_far_p8w8_n64_h2048(
    const unsigned char *__restrict__ a, const float *__restrict__ as,
    const unsigned char *__restrict__ w, const float *__restrict__ ws, __bf16 *__restrict__ c, int m,
    int n, int k, int ldc, FarArgs fa) {
  (void)k;
  i8p_gemm_n64<true>(a, as, w, ws, c, m, n, (long)ldc, &fa);
}

// Multi-M-tile plain-int8 out / o projection (MT = 2 for M in 17..32, MT = 4 for M in 33..64):
// each workgroup reads each W8 weight tile ONCE across all MT M-tiles (2x..4x fewer weight DRAM
// reads) and optionally fuses FN164's mixer-out all-reduce into its epilogue (`grid = [N/64, 1, 1]`).
template <int MT, bool FAR>
__device__ __forceinline__ void i8p_gemm_n64_mt(const unsigned char *__restrict__ A,
                                                const float *__restrict__ As,
                                                const unsigned char *__restrict__ W,
                                                const float *__restrict__ Ws,
                                                __bf16 *__restrict__ C, int M, int N, long LDC,
                                                const FarArgs *fa) {
  constexpr int BM = 16 * MT, BN = 64, NT = 128, KSTEP = 8, KT = I8R_K / 128, PF = 2;
  static_assert(KT % PF == 0, "the ring divides K");
  __shared__ float ss[BM * 16];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int n0 = (int)blockIdx.x * BN;
  __shared__ unsigned far_s;
  if (FAR) i8far_begin(*fa, far_s);
  const unsigned char *bbase = W + ((long)(n0 / 16) + wave) * (long)I8R_K * 16
                               + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  const unsigned char *abase[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int ar = min(mt * 16 + (lane & 15), M - 1);
    abase[mt] = A + (long)ar * I8R_K + (lane >> 4) * 8;
  }
  const int wcol = n0 + wave * 16 + (lane & 15);
  const float wsv = Ws[min(wcol, N - 1)];
  for (int i = tid; i < BM * 16; i += NT) {
    const int r = i >> 4;
    ss[i] = r < M ? As[(long)r * 16 + (i & 15)] : 0.f;
  }
  uint2_t rb[PF][KSTEP];
  auto fetch_b = [&](int p, int kt) {
#pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks)
      rb[p][ks] = __builtin_nontemporal_load((const uint2_t *)(bbase + ((long)kt * KSTEP + ks) * 256));
  };
#pragma unroll
  for (int p = 0; p < PF; ++p) fetch_b(p, p);
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

  floatx8 acc[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[mt][e] = 0.f;

#pragma unroll 1
  for (int kt0 = 0; kt0 < KT; kt0 += PF) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      const int kt = kt0 + p;
      uint2_t ra[MT][KSTEP];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int ks = 0; ks < KSTEP; ++ks)
          ra[mt][ks] = *(const uint2_t *)(abase[mt] + kt * 128 + ks * 16);
      intx8 tile[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int e = 0; e < 8; ++e) tile[mt][e] = 0;
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks) {
        const uint2_t bv = rb[p][ks];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) tile[mt] = i8_wmma(ra[mt][ks], bv, tile[mt]);
      }
      if (kt + PF < KT) fetch_b(p, kt + PF);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int row = mt * 16 + i8_acc_row(lane, e);
          acc[mt][e] = __builtin_fmaf((float)tile[mt][e], ss[row * 16 + kt], acc[mt][e]);
        }
      }
    }
  }
  if constexpr (!FAR) {
    if (wcol < N) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int row = mt * 16 + i8_acc_row(lane, e);
          if (row < M) C[(long)row * LDC + wcol] = (__bf16)(acc[mt][e] * wsv);
        }
      }
    }
  }
  if (FAR) {
    __shared__ __bf16 far_p[BM * BN];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = mt * 16 + i8_acc_row(lane, e);
        far_p[row * BN + wave * 16 + (lane & 15)] = (__bf16)(acc[mt][e] * wsv);
      }
    }
    i8far_exchange<BM, NT>(far_p, 0, M, *fa, far_s);
  }
}

extern "C" __global__ __launch_bounds__(128) void fn111i_t8_p8w8_n64_mt2_ldc(
    const unsigned char *__restrict__ a, const float *__restrict__ as,
    const unsigned char *__restrict__ w, const float *__restrict__ ws, __bf16 *__restrict__ c, int m,
    int n, int k, int ldc) {
  (void)k;
  i8p_gemm_n64_mt<2, false>(a, as, w, ws, c, m, n, (long)ldc, nullptr);
}
extern "C" __global__ __launch_bounds__(128) void fn164i_far_p8w8_n64_mt2_h2048(
    const unsigned char *__restrict__ a, const float *__restrict__ as,
    const unsigned char *__restrict__ w, const float *__restrict__ ws, __bf16 *__restrict__ c, int m,
    int n, int k, int ldc, FarArgs fa) {
  (void)k;
  i8p_gemm_n64_mt<2, true>(a, as, w, ws, c, m, n, (long)ldc, &fa);
}
extern "C" __global__ __launch_bounds__(128) void fn111i_t8_p8w8_n64_mt4_ldc(
    const unsigned char *__restrict__ a, const float *__restrict__ as,
    const unsigned char *__restrict__ w, const float *__restrict__ ws, __bf16 *__restrict__ c, int m,
    int n, int k, int ldc) {
  (void)k;
  i8p_gemm_n64_mt<4, false>(a, as, w, ws, c, m, n, (long)ldc, nullptr);
}
extern "C" __global__ __launch_bounds__(128) void fn164i_far_p8w8_n64_mt4_h2048(
    const unsigned char *__restrict__ a, const float *__restrict__ as,
    const unsigned char *__restrict__ w, const float *__restrict__ ws, __bf16 *__restrict__ c, int m,
    int n, int k, int ldc, FarArgs fa) {
  (void)k;
  i8p_gemm_n64_mt<4, true>(a, as, w, ws, c, m, n, (long)ldc, &fa);
}

// 64-WG (`BN=32`) P2P exchange for H=2048 (`4 int4` = 32 bf16 cols per WG, `W16 = 256`).
template <int BM, int NT>
__device__ __forceinline__ void i8far_exchange_n32(const __bf16 *sp, const int m0, const int M,
                                                   const FarArgs &fa, const unsigned &s_sh) {
  constexpr int W16 = 2048 / 8;
  constexpr int NI = (BM * 4 + NT - 1) / NT;
  __syncthreads();
  const unsigned s = s_sh;
  const int wg = (int)blockIdx.x;
  const int items = min(BM, M - m0) * 4;
  const int slot = (int)(s & 1u);
  int4 *ps = fa.peer + (size_t)slot * fa.stride16;
  const int4 *ms = fa.my + (size_t)slot * fa.stride16;
  const int4 *s16 = reinterpret_cast<const int4 *>(sp);
  int4 o[NI];
#pragma unroll
  for (int j = 0; j < NI; ++j) {
    const int i = (int)threadIdx.x + j * NT;
    if (i < items) {
      const int k = (m0 + (i >> 2)) * W16 + wg * 4 + (i & 3);
      o[j] = s16[i];
      ps[k] = o[j];
    }
  }
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    i8far_rel(&fa.pflags[wg], s);
    const unsigned long long t0 = wall_clock64();
    while (i8far_acq(&fa.mflags[wg]) < s) {
      if (wall_clock64() - t0 > 4000000000ull) { atomicAdd(&fa.diag[0], 1u); __builtin_trap(); }
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < NI; ++j) {
    const int i = (int)threadIdx.x + j * NT;
    if (i < items) {
      const int k = (m0 + (i >> 2)) * W16 + wg * 4 + (i & 3);
      fa.red[k] = i8far_vadd(o[j], ms[k]);
    }
  }
}

// 64-WG (`BN=32`) intra-WG split-K=2 plain-int8 out / o projection for m <= 16:
// fills all 64 CUs on gfx1201 (64 WGs x 4 waves = 256 waves, half the K-loop depth per wave).
template <bool FAR>
__device__ __forceinline__ void i8p_gemm_n32_sk2(const unsigned char *__restrict__ A,
                                                 const float *__restrict__ As,
                                                 const unsigned char *__restrict__ W,
                                                 const float *__restrict__ Ws,
                                                 __bf16 *__restrict__ C, int M, int N, long LDC,
                                                 const FarArgs *fa) {
  constexpr int BM = 16, BN = 32, NT = 128, KSTEP = 8, KT = I8R_K / 128, KT_HALF = KT / 2, PF = 2;
  static_assert(KT_HALF % PF == 0, "the split-K half divides PF");
  __shared__ float ss[BM * 16];
  __shared__ float red[2][16][16];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int n_wave = wave & 1, k_half = wave >> 1;
  const int n0 = (int)blockIdx.x * BN;
  const int m0 = (int)blockIdx.y * BM;
  if (m0 >= M) return;
  __shared__ unsigned far_s;
  if (FAR) i8far_begin(*fa, far_s);
  const unsigned char *bbase = W + ((long)(n0 / 16) + n_wave) * (long)I8R_K * 16
                               + (long)(lane & 15) * 16 + (long)(lane >> 4) * 8;
  const int ar = min(m0 + (lane & 15), M - 1);
  const unsigned char *abase = A + (long)ar * I8R_K + (lane >> 4) * 8;
  constexpr int SV = BM * 16 / NT;
  float sv[SV];
#pragma unroll
  for (int j = 0; j < SV; ++j) {
    const int i = tid + j * NT;
    sv[j] = As[(long)min(m0 + (i >> 4), M - 1) * 16 + (i & 15)];
  }
  const int wcol = n0 + n_wave * 16 + (lane & 15);
  const float wsv = Ws[min(wcol, N - 1)];
  const int k_base = k_half * KT_HALF;
  const int k_end = k_base + KT_HALF;
  uint2_t rb[PF][KSTEP], ra[PF][KSTEP];
  auto fetch = [&](int p, int kt) {
#pragma unroll
    for (int ks = 0; ks < KSTEP; ++ks) {
      rb[p][ks] = __builtin_nontemporal_load((const uint2_t *)(bbase + ((long)kt * KSTEP + ks) * 256));
      ra[p][ks] = *(const uint2_t *)(abase + kt * 128 + ks * 16);
    }
  };
#pragma unroll
  for (int p = 0; p < PF; ++p) fetch(p, k_base + p);
#pragma unroll
  for (int j = 0; j < SV; ++j) {
    const int i = tid + j * NT;
    ss[i] = m0 + (i >> 4) < M ? sv[j] : 0.f;
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

  floatx8 acc;
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] = 0.f;
#pragma unroll 1
  for (int kt0 = k_base; kt0 < k_end; kt0 += PF) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      const int kt = kt0 + p;
      intx8 tile;
#pragma unroll
      for (int e = 0; e < 8; ++e) tile[e] = 0;
#pragma unroll
      for (int ks = 0; ks < KSTEP; ++ks) tile = i8_wmma(ra[p][ks], rb[p][ks], tile);
      if (kt + PF < k_end) fetch(p, kt + PF);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        acc[e] = __builtin_fmaf((float)tile[e], ss[i8_acc_row(lane, e) * 16 + kt], acc[e]);
    }
  }
  if (k_half == 1) {
#pragma unroll
    for (int e = 0; e < 8; ++e) red[n_wave][i8_acc_row(lane, e)][lane & 15] = acc[e];
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
  if constexpr (!FAR) {
    if (k_half == 0 && wcol < N) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = i8_acc_row(lane, e);
        const int row = m0 + r;
        if (row < M) C[(long)row * LDC + wcol] = (__bf16)((acc[e] + red[n_wave][r][lane & 15]) * wsv);
      }
    }
  } else {
    __shared__ __bf16 far_p[BM * BN];
    if (k_half == 0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = i8_acc_row(lane, e);
        far_p[r * BN + n_wave * 16 + (lane & 15)] =
            (__bf16)((acc[e] + red[n_wave][r][lane & 15]) * wsv);
      }
    }
    i8far_exchange_n32<BM, NT>(far_p, m0, M, *fa, far_s);
  }
}

extern "C" __global__ __launch_bounds__(128) void fn111i_t8_p8w8_n32_ldc(
    const unsigned char *__restrict__ a, const float *__restrict__ as,
    const unsigned char *__restrict__ w, const float *__restrict__ ws, __bf16 *__restrict__ c, int m,
    int n, int k, int ldc) {
  (void)k;
  i8p_gemm_n32_sk2<false>(a, as, w, ws, c, m, n, (long)ldc, nullptr);
}
extern "C" __global__ __launch_bounds__(128) void fn164i_far_p8w8_n32_h2048(
    const unsigned char *__restrict__ a, const float *__restrict__ as,
    const unsigned char *__restrict__ w, const float *__restrict__ ws, __bf16 *__restrict__ c, int m,
    int n, int k, int ldc, FarArgs fa) {
  (void)k;
  i8p_gemm_n32_sk2<true>(a, as, w, ws, c, m, n, (long)ldc, &fa);
}
#endif
