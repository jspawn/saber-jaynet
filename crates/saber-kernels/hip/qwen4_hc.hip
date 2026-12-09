// Qwen4-35B-A3B (qwen4_moe) hyper-connections (H = 2048, S = 4, W = 8192, R = 256),
// DFlash2 stream-mean tap, and sigmoid GDN norm+quant for MXFP4 W4A8.
//
// Built with -ffp-contract=off (saber-kbuild EXTRA_FLAGS) so every fp32 op matches the host
// reference bit for bit; `q4_gdn_norm_quant_sig_t256` opts into contraction via pragma just like
// `mxfp4_quant.hip`.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "macaq_had.h"
#include "macaq_i8.h"

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float floatx8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float q4_bf(float x) { return (float)(__bf16)x; }
__device__ __forceinline__ float q4_ld(const __bf16 *p) { return (float)*p; }
__device__ __forceinline__ floatx8 q4_wmma(bf16x8 a, bf16x8 b, floatx8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
union Q4Vec8 { uint4 u4; __bf16 h[8]; bf16x8 v; };

#define Q4_H 2048                  // hidden per stream
#define Q4_S 4                     // hc_count
#define Q4_W (Q4_H * Q4_S)         // 8,192
#define Q4_R 256                   // hc_lowrank
#define Q4_NI 4                    // injection logits
#define Q4_PSTR 272                // partial row stride (17 column tiles x 16)
#define Q4_A_WAVES 6               // down: 17 tiles <= 6 waves x 3 tiles/wave
#define Q4_A_TPW 3

__device__ __forceinline__ float q4_hexp(float t) {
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
__device__ __forceinline__ float q4_sigmoid(float v) { return 1.f / (1.f + q4_hexp(-v)); }
__device__ __forceinline__ float q4_silu(float v) { return v * q4_sigmoid(v); }

__device__ __forceinline__ float q4_gain(const __bf16 *inj, int row, int s) {
  return 2.f * q4_sigmoid(q4_ld(inj + (long)row * Q4_NI + s) * 0.25f);
}

// MODE 0 MIX, MODE 1 EXPAND, MODE 2 COMBINE
template <int MODE>
__device__ __forceinline__ void q4_x8(const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk,
                                      float gain, int row, int s, int i, float x[8]) {
  Q4Vec8 v;
  if (MODE == 1) {
    v.u4 = *(const uint4 *)(src + (long)row * Q4_H + i);
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = (float)v.h[j];
  } else if (MODE == 0) {
    v.u4 = *(const uint4 *)(src + (long)row * Q4_W + s * Q4_H + i);
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = (float)v.h[j];
  } else {
    Q4Vec8 b;
    v.u4 = *(const uint4 *)(src + (long)row * Q4_W + s * Q4_H + i);
    b.u4 = *(const uint4 *)(blk + (long)row * Q4_H + i);
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = q4_bf((float)v.h[j] + (float)b.h[j] * gain);
  }
}

// ==================================================================================== DOWN
// grid (4 * sps, ceil(M / (16 * MF))), block Q4_A_WAVES * 32 = 192 threads.
// Valid sps values: 1, 2, 4, 8, 16, 32 (so kw = 2048 / sps is a multiple of 64).
template <int MODE, int MF, int NINJ>
__device__ __forceinline__ void q4_hc_down_body(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw, const __bf16 *__restrict__ wdn,
    const __bf16 *__restrict__ wij, float *__restrict__ part, float *__restrict__ rr,
    int *__restrict__ cnt, __bf16 *__restrict__ lora, __bf16 *__restrict__ inj_out, int m,
    int sps, float eps) {
  constexpr int MB = 16 * MF;
  constexpr int NCOL = Q4_R + NINJ;
  constexpr int NTILE = (NCOL + 15) / 16;  // 17 for NINJ=4, 16 for NINJ=0
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int q = blockIdx.x, s = q / sps, qi = q - s * sps;
  const int kw = Q4_H / sps, k0 = qi * kw;
  const int m0 = (int)blockIdx.y * MB;
  __shared__ float s_rr[MB];
  __shared__ int s_last;

  // ---- phase 1: per-row stream norm factor
  for (int rl = wave; rl < MB; rl += Q4_A_WAVES) {
    const int r = m0 + rl;
    if (r >= m) break;
    const float gain = MODE == 2 ? q4_gain(inj, r, s) : 0.f;
    float acc = 0.f;
#pragma unroll 2
    for (int c = 0; c < Q4_H / 256; ++c) {
      float x[8];
      q4_x8<MODE>(src, blk, gain, r, s, c * 256 + lane * 8, x);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc = acc + x[j] * x[j];
      if (MODE != 0 && qi == 0) {
        Q4Vec8 o;
#pragma unroll
        for (int j = 0; j < 8; ++j) o.h[j] = (__bf16)x[j];
        *(uint4 *)(hid + (long)r * Q4_W + s * Q4_H + c * 256 + lane * 8) = o.u4;
      }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc = acc + __shfl_xor(acc, o, 32);
    const float mean = acc / (float)Q4_H;
    const float f = 1.f / sqrtf(mean + eps);
    if (lane == 0) {
      s_rr[rl] = f;
      if (qi == 0) rr[(long)r * Q4_S + s] = f;
    }
  }
  __syncthreads();

  // ---- phase 2: slice WMMA chains
  const int row = lane & 15, kh = (lane >> 4) * 8;
  int arow[MF];
  float af_rr[MF], af_gain[MF];
#pragma unroll
  for (int mf = 0; mf < MF; ++mf) {
    const int ar = min(m0 + mf * 16 + row, m - 1);
    arow[mf] = ar;
    af_rr[mf] = s_rr[ar - m0];
    af_gain[mf] = MODE == 2 ? q4_gain(inj, ar, s) : 0.f;
  }
  const __bf16 *bp[Q4_A_TPW];
#pragma unroll
  for (int t = 0; t < Q4_A_TPW; ++t) {
    const int j = wave + Q4_A_WAVES * t;
    const int n = min(j * 16 + row, NCOL - 1);
    bp[t] = (NINJ > 0 && n >= Q4_R ? wij + (long)(n - Q4_R) * Q4_W : wdn + (long)n * Q4_W) +
            s * Q4_H + kh;
  }
  floatx8 acc[MF][Q4_A_TPW];
#pragma unroll
  for (int mf = 0; mf < MF; ++mf)
#pragma unroll
    for (int t = 0; t < Q4_A_TPW; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[mf][t][e] = 0.f;

  const int ksteps = kw / 16;
  constexpr int UNR = 4;
  for (int ks = 0; ks < ksteps; ks += UNR) {
    bf16x8 af[UNR][MF], wf[UNR][Q4_A_TPW];
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
      const int i = k0 + (ks + u) * 16 + kh;
#pragma unroll
      for (int t = 0; t < Q4_A_TPW; ++t) wf[u][t] = *(const bf16x8 *)(bp[t] + k0 + (ks + u) * 16);
      Q4Vec8 wv;
      wv.u4 = *(const uint4 *)(nw + s * Q4_H + i);
#pragma unroll
      for (int mf = 0; mf < MF; ++mf) {
        float x[8];
        q4_x8<MODE>(src, blk, af_gain[mf], arow[mf], s, i, x);
        Q4Vec8 a;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float tt = x[j] * af_rr[mf];
          a.h[j] = (__bf16)(tt + tt * (float)wv.h[j]);
        }
        af[u][mf] = a.v;
      }
    }
#pragma unroll
    for (int u = 0; u < UNR; ++u)
#pragma unroll
      for (int t = 0; t < Q4_A_TPW; ++t) {
        if (wave + Q4_A_WAVES * t >= NTILE) continue;
#pragma unroll
        for (int mf = 0; mf < MF; ++mf) acc[mf][t] = q4_wmma(af[u][mf], wf[u][t], acc[mf][t]);
      }
  }
#pragma unroll
  for (int t = 0; t < Q4_A_TPW; ++t) {
    const int col = (wave + Q4_A_WAVES * t) * 16 + (lane & 15);
    if (col >= NCOL) continue;
#pragma unroll
    for (int mf = 0; mf < MF; ++mf)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = m0 + mf * 16 + (lane >> 4) * 8 + e;
        if (r < m) part[((long)q * m + r) * Q4_PSTR + col] = acc[mf][t][e];
      }
  }

  // ---- phase 3: last arrival reduces slices
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    s_last = atomicAdd(&cnt[blockIdx.y], 1) == (int)gridDim.x - 1;
  }
  __syncthreads();
  if (!s_last) return;
  if (tid == 0) cnt[blockIdx.y] = 0;
  __threadfence();
  const int nrow = min(MB, m - m0), ks_n = (int)gridDim.x;
  for (int idx = tid; idx < nrow * NCOL; idx += Q4_A_WAVES * 32) {
    const int rl = idx / NCOL, n = idx - rl * NCOL, r = m0 + rl;
    float a = part[(long)r * Q4_PSTR + n];
    for (int k = 1; k < ks_n; ++k) a = a + part[((long)k * m + r) * Q4_PSTR + n];
    const float d = q4_bf(a);
    if (n < Q4_R) lora[(long)r * Q4_R + n] = (__bf16)q4_silu(d * 0.25f);
    else inj_out[(long)r * Q4_NI + (n - Q4_R)] = (__bf16)d;
  }
}

#define Q4_DOWN(NAME, MODE, MF, NINJ)                                                             \
  extern "C" __global__ __launch_bounds__(Q4_A_WAVES * 32) void NAME(                             \
      const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk,                             \
      const __bf16 *__restrict__ inj, __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,    \
      const __bf16 *__restrict__ wdn, const __bf16 *__restrict__ wij, float *__restrict__ part,   \
      float *__restrict__ rr, int *__restrict__ cnt, __bf16 *__restrict__ lora,                   \
      __bf16 *__restrict__ inj_out, int m, int sps, float eps) {                                  \
    q4_hc_down_body<MODE, MF, NINJ>(src, blk, inj, hid, nw, wdn, wij, part, rr, cnt, lora,        \
                                    inj_out, m, sps, eps);                                        \
  }
#define Q4_DOWN_MF(SUF, MF)                                                                       \
  Q4_DOWN(q4_hc_down_mix_mf##SUF, 0, MF, 4)                                                       \
  Q4_DOWN(q4_hc_down_expand_mf##SUF, 1, MF, 4)                                                    \
  Q4_DOWN(q4_hc_down_combine_mf##SUF, 2, MF, 4)                                                   \
  Q4_DOWN(q4_hc_down_final_mf##SUF, 2, MF, 0)
Q4_DOWN_MF(1, 1)
Q4_DOWN_MF(2, 2)

// ====================================================================================== UP
// grid (Q4_H / (16 * Q4_B_WAVES) = 32, ceil(M / (16 * MF))), block Q4_B_WAVES * 32 = 128 threads.
#define Q4_B_WAVES 4
template <int MF, int QUANT>
__device__ __forceinline__ void q4_hc_up_body(
    const __bf16 *__restrict__ hid, const float *__restrict__ rr, const __bf16 *__restrict__ nw,
    const __bf16 *__restrict__ lora, const __bf16 *__restrict__ wup, __bf16 *__restrict__ bi,
    unsigned char *__restrict__ q8, float *__restrict__ scale, float *__restrict__ amax,
    int *__restrict__ cnt, __bf16 *__restrict__ gdbg, int m) {
  (void)gdbg;
  constexpr int MB = 16 * MF;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int c0 = ((int)blockIdx.x * Q4_B_WAVES + wave) * 16;
  const int m0 = (int)blockIdx.y * MB;
  const int row = lane & 15, kh = (lane >> 4) * 8;
  __shared__ float s_amax[Q4_B_WAVES][MB];
  __shared__ int s_last;

  const __bf16 *ap[MF];
#pragma unroll
  for (int mf = 0; mf < MF; ++mf) ap[mf] = lora + (long)min(m0 + mf * 16 + row, m - 1) * Q4_R + kh;
  const __bf16 *bp[Q4_S];
#pragma unroll
  for (int s = 0; s < Q4_S; ++s) bp[s] = wup + (long)(s * Q4_H + c0 + row) * Q4_R + kh;
  floatx8 acc[MF][Q4_S];
#pragma unroll
  for (int mf = 0; mf < MF; ++mf)
#pragma unroll
    for (int s = 0; s < Q4_S; ++s)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[mf][s][e] = 0.f;
  constexpr int UNR = 4;
#pragma unroll 1
  for (int ks = 0; ks < Q4_R / 16; ks += UNR) {
    bf16x8 af[UNR][MF], wf[UNR][Q4_S];
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
#pragma unroll
      for (int mf = 0; mf < MF; ++mf) af[u][mf] = *(const bf16x8 *)(ap[mf] + (ks + u) * 16);
#pragma unroll
      for (int s = 0; s < Q4_S; ++s) wf[u][s] = *(const bf16x8 *)(bp[s] + (ks + u) * 16);
    }
#pragma unroll
    for (int u = 0; u < UNR; ++u)
#pragma unroll
      for (int s = 0; s < Q4_S; ++s)
#pragma unroll
        for (int mf = 0; mf < MF; ++mf) acc[mf][s] = q4_wmma(af[u][mf], wf[u][s], acc[mf][s]);
  }

  const int col = c0 + (lane & 15);
  float wcol[Q4_S];
#pragma unroll
  for (int s = 0; s < Q4_S; ++s) wcol[s] = q4_ld(nw + s * Q4_H + col);
#pragma unroll
  for (int mf = 0; mf < MF; ++mf) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rl = mf * 16 + (lane >> 4) * 8 + e, r = m0 + rl;
      const int rc = min(r, m - 1);
      float a = 0.f;
#pragma unroll
      for (int s = 0; s < Q4_S; ++s) {
        const float g = q4_bf(acc[mf][s][e]);
        const float tt = q4_ld(hid + (long)rc * Q4_W + s * Q4_H + col) * rr[(long)rc * Q4_S + s];
        const float xn = q4_bf(tt + tt * wcol[s]);
        a = a + q4_sigmoid(g) * xn;
      }
      const float y = q4_bf(a * 0.25f);
      if (r < m) bi[(long)r * Q4_H + col] = (__bf16)y;
      if (QUANT) {
        float v = fabsf(y);
#pragma unroll
        for (int o = 8; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 16));
        if ((lane & 15) == 0) s_amax[wave][rl] = v;
      }
    }
  }
  if (!QUANT) return;
  __syncthreads();
  for (int rl = tid; rl < MB; rl += Q4_B_WAVES * 32) {
    float v = s_amax[0][rl];
#pragma unroll
    for (int w = 1; w < Q4_B_WAVES; ++w) v = fmaxf(v, s_amax[w][rl]);
    if (m0 + rl < m) amax[(long)blockIdx.x * m + m0 + rl] = v;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    s_last = atomicAdd(&cnt[blockIdx.y], 1) == (int)gridDim.x - 1;
  }
  __syncthreads();
  if (!s_last) return;
  if (tid == 0) cnt[blockIdx.y] = 0;
  __threadfence();
  __shared__ float s_rs[MB];
  const int nrow = min(MB, m - m0);
  for (int rl = tid; rl < nrow; rl += Q4_B_WAVES * 32) {
    const int r = m0 + rl;
    float v = 0.f;
    for (int g = 0; g < (int)gridDim.x; ++g) v = fmaxf(v, amax[(long)g * m + r]);
    const float sc = fmaxf(v * (1.f / 448.f), 1.f / (448.f * 512.f));
    scale[r] = sc;
    s_rs[rl] = 1.f / sc;
  }
  __syncthreads();
  constexpr int GPR = Q4_H / 8;
  for (int idx = tid; idx < nrow * GPR; idx += Q4_B_WAVES * 32) {
    const int rl = idx / GPR, g = idx - rl * GPR, r = m0 + rl;
    Q4Vec8 v;
    v.u4 = *(const uint4 *)(bi + (long)r * Q4_H + g * 8);
    const float rs = s_rs[rl];
    unsigned lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const float a = fminf(fmaxf((float)v.h[j] * rs, -448.f), 448.f);
      const float b = fminf(fmaxf((float)v.h[j + 1] * rs, -448.f), 448.f);
      lo |= (__builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false) & 0xffffu) << (j * 8);
    }
#pragma unroll
    for (int j = 4; j < 8; j += 2) {
      const float a = fminf(fmaxf((float)v.h[j] * rs, -448.f), 448.f);
      const float b = fminf(fmaxf((float)v.h[j + 1] * rs, -448.f), 448.f);
      hi |= (__builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false) & 0xffffu) << ((j - 4) * 8);
    }
    ((uint2 *)(q8 + (long)r * Q4_H))[g] = make_uint2(lo, hi);
  }
}

#define Q4_UP(NAME, MF, QUANT)                                                                    \
  extern "C" __global__ __launch_bounds__(Q4_B_WAVES * 32) void NAME(                             \
      const __bf16 *__restrict__ hid, const float *__restrict__ rr,                               \
      const __bf16 *__restrict__ nw, const __bf16 *__restrict__ lora,                             \
      const __bf16 *__restrict__ wup, __bf16 *__restrict__ bi, unsigned char *__restrict__ q8,    \
      float *__restrict__ scale, float *__restrict__ amax, int *__restrict__ cnt,                 \
      __bf16 *__restrict__ gdbg, int m) {                                                         \
    q4_hc_up_body<MF, QUANT>(hid, rr, nw, lora, wup, bi, q8, scale, amax, cnt, gdbg, m);          \
  }
Q4_UP(q4_hc_up_bf16_mf1, 1, 0)
Q4_UP(q4_hc_up_bf16_mf2, 2, 0)
Q4_UP(q4_hc_up_q8_mf1, 1, 1)
Q4_UP(q4_hc_up_q8_mf2, 2, 1)

// Standalone HC combine: out[r, s, c] = bf16(res[r, s, c] + blk[r, c] * 2*sigmoid(inj[r, s]/4))
// grid (m, 4), block 256 (each thread handles 8 elements -> 256 * 8 = 2048 = Q4_H).
extern "C" __global__ __launch_bounds__(256) void q4_hc_combine(
    const __bf16 *__restrict__ res, const __bf16 *__restrict__ blk,
    const __bf16 *__restrict__ inj, __bf16 *__restrict__ out, int m) {
  const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
  if (r >= m) return;
  const float gain = q4_gain(inj, r, s);
  Q4Vec8 rv, bv, ov;
  rv.u4 = *(const uint4 *)(res + (long)r * Q4_W + s * Q4_H + tid * 8);
  bv.u4 = *(const uint4 *)(blk + (long)r * Q4_H + tid * 8);
#pragma unroll
  for (int j = 0; j < 8; ++j) ov.h[j] = (__bf16)((float)rv.h[j] + (float)bv.h[j] * gain);
  *(uint4 *)(out + (long)r * Q4_W + s * Q4_H + tid * 8) = ov.u4;
}

// DFlash2 auxiliary hidden-state tap: mean across the 4 HC streams into [m, 2048].
// grid (m), block 256 (8 elements per thread).
extern "C" __global__ __launch_bounds__(256) void q4_hc_stream_mean(
    const __bf16 *__restrict__ hid, __bf16 *__restrict__ out, int m) {
  const int r = blockIdx.x, tid = threadIdx.x;
  if (r >= m) return;
  Q4Vec8 v0, v1, v2, v3, ov;
  const __bf16 *base = hid + (long)r * Q4_W + tid * 8;
  v0.u4 = *(const uint4 *)(base + 0 * Q4_H);
  v1.u4 = *(const uint4 *)(base + 1 * Q4_H);
  v2.u4 = *(const uint4 *)(base + 2 * Q4_H);
  v3.u4 = *(const uint4 *)(base + 3 * Q4_H);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float sum = ((float)v0.h[j] + (float)v1.h[j]) + ((float)v2.h[j] + (float)v3.h[j]);
    ov.h[j] = (__bf16)(sum * 0.25f);
  }
  *(uint4 *)(out + (long)r * Q4_H + tid * 8) = ov.u4;
}

// Sigmoid-gated GDN RMSNorm + per-token E4M3 quant (SIG_GDN_NORM_QUANT ABI).
// Mirrors mxfp4_quant.hip::saber_gdn_norm_quant_impl with sigmoid(z) instead of silu(z).
extern "C" __global__ __launch_bounds__(256) void q4_gdn_norm_quant_sig_t256(
    const __bf16 *__restrict__ x, const __bf16 *__restrict__ z, long zs,
    const __bf16 *__restrict__ w, unsigned char *__restrict__ q, float *__restrict__ scale,
    int N, float eps) {
#pragma clang fp contract(fast)
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  x += (long)row * N; z += (long)row * zs; q += (long)row * N;
  constexpr int ART = 256;
  constexpr int MAXG = 5;
  const int NV = N >> 3;
  float sv[MAXG][8];
  float amax = 0.f;
#pragma unroll
  for (int ng = 0; ng < MAXG; ++ng) {
    const int g = tid + ng * ART;
    if (g >= NV) break;
    Q4Vec8 vx, vz, vw;
    vx.u4 = ((const uint4 *)x)[g];
#pragma unroll
    for (int j = 0; j < 8; ++j) sv[ng][j] = (float)vx.h[j];
    float ssq = sv[ng][1] * sv[ng][1];
    ssq = __builtin_fmaf(sv[ng][0], sv[ng][0], ssq);
#pragma unroll
    for (int j = 2; j < 8; ++j) ssq = __builtin_fmaf(sv[ng][j], sv[ng][j], ssq);
    for (int o = 8; o; o >>= 1) ssq += __shfl_xor(ssq, o, 16);
    const float inv = rsqrtf(ssq * (1.f / 128.f) + eps);
    vz.u4 = ((const uint4 *)z)[g];
    vw.u4 = ((const uint4 *)w)[g & 15];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float zz = (float)vz.h[j];
      const float sg = 1.f / (1.f + expf(-zz));
      const float nv = (float)(__bf16)(((sv[ng][j] * inv) * (float)vw.h[j]) * sg);
      sv[ng][j] = nv;
      amax = fmaxf(amax, fabsf(nv));
    }
  }
  __shared__ float lds[ART / 32];
  for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_down(amax, o));
  if ((tid & 31) == 0) lds[tid >> 5] = amax;
  __syncthreads();
  if (tid < ART / 32) {
    float v = lds[tid];
    for (int o = ART / 64; o; o >>= 1) v = fmaxf(v, __shfl_down(v, o));
    if (tid == 0) lds[0] = v;
  }
  __syncthreads();
  const float sc = fmaxf(lds[0] * (1.f / 448.f), 1.f / (448.f * 512.f));
  const float rs = 1.f / sc;
  if (tid == 0) scale[row] = sc;
#pragma unroll
  for (int mg = 0; mg < MAXG; ++mg) {
    const int g = tid + mg * ART;
    if (g >= NV) break;
    unsigned lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const float a = fminf(fmaxf(sv[mg][j] * rs, -448.f), 448.f);
      const float b = fminf(fmaxf(sv[mg][j + 1] * rs, -448.f), 448.f);
      lo |= (__builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false) & 0xffffu) << (j * 8);
    }
#pragma unroll
    for (int j = 4; j < 8; j += 2) {
      const float a = fminf(fmaxf(sv[mg][j] * rs, -448.f), 448.f);
      const float b = fminf(fmaxf(sv[mg][j + 1] * rs, -448.f), 448.f);
      hi |= (__builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false) & 0xffffu) << ((j - 4) * 8);
    }
    ((uint2 *)q)[g] = make_uint2(lo, hi);
  }
}

// Sigmoid-gated GDN RMSNorm + MACaQ per-channel scale + block-32 Hadamard + A-tiled INT8 quant
// (SIG_GDN_NORM_QUANT_HAD ABI). Matches q4_gdn_norm_quant_sig_t256 up to bf16-rounded nv, then
// applies macaq_had32 + macaq_i8 per-token int8 quantization stored in A-tiled fragment order.
extern "C" __global__ __launch_bounds__(256) void q4_gdn_norm_quant_sig_hadi8_t256(
    const __bf16 *__restrict__ x, const __bf16 *__restrict__ z, long zs,
    const __bf16 *__restrict__ w, unsigned char *__restrict__ q, float *__restrict__ scale,
    int N, float eps, const float *__restrict__ had_t) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  x += (long)row * N; z += (long)row * zs;
  const int mt = row >> 4, lrow = row & 15, kst = N >> 4;
  constexpr int ART = 256;
  constexpr int MAXG = 5;
  const int NV = N >> 3;
  float sv[MAXG][8];
  float amax = 0.f;
#pragma unroll
  for (int ng = 0; ng < MAXG; ++ng) {
    const int g = tid + ng * ART;
    if (g >= NV) break;
    Q4Vec8 vx, vz, vw;
    vx.u4 = ((const uint4 *)x)[g];
#pragma unroll
    for (int j = 0; j < 8; ++j) sv[ng][j] = (float)vx.h[j];
    float ssq = sv[ng][1] * sv[ng][1];
    ssq = __builtin_fmaf(sv[ng][0], sv[ng][0], ssq);
#pragma unroll
    for (int j = 2; j < 8; ++j) ssq = __builtin_fmaf(sv[ng][j], sv[ng][j], ssq);
    for (int o = 8; o; o >>= 1) ssq += __shfl_xor(ssq, o, 16);
    const float inv = rsqrtf(ssq * (1.f / 128.f) + eps);
    vz.u4 = ((const uint4 *)z)[g];
    vw.u4 = ((const uint4 *)w)[g & 15];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float zz = (float)vz.h[j];
      const float sg = 1.f / (1.f + expf(-zz));
      sv[ng][j] = (float)(__bf16)(((sv[ng][j] * inv) * (float)vw.h[j]) * sg);
    }
    macaq_had32(sv[ng], had_t + 8 * g, tid);
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(sv[ng][j]));
  }
  __shared__ float lds[ART / 32];
  for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_down(amax, o));
  if ((tid & 31) == 0) lds[tid >> 5] = amax;
  __syncthreads();
  if (tid < ART / 32) {
    float v = lds[tid];
    for (int o = ART / 64; o; o >>= 1) v = fmaxf(v, __shfl_down(v, o));
    if (tid == 0) lds[0] = v;
  }
  __syncthreads();
  const float sc = fmaxf(__fdiv_rn(lds[0], 127.f), 1e-30f);
  const float inv_sc = __fdiv_rn(1.0f, sc);
  if (tid == 0) scale[row] = sc;
#pragma unroll
  for (int mg = 0; mg < MAXG; ++mg) {
    const int g = tid + mg * ART;
    if (g >= NV) break;
    unsigned lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) lo |= macaq_i8_code_inv(sv[mg][j], inv_sc) << (j * 8);
#pragma unroll
    for (int j = 4; j < 8; ++j) hi |= macaq_i8_code_inv(sv[mg][j], inv_sc) << ((j - 4) * 8);
    ((uint2 *)q)[((long)mt * kst + (g >> 1)) * 32 + lrow + 16 * (g & 1)] = make_uint2(lo, hi);
  }
}
