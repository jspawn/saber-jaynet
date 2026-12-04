// Qwen4-35B-A3B (qwen4_moe) PLE gate and dilated short conv kernels (H = 2048, S = 4, W = 8192).
// Mirrors flashnext_glue.hip's PLE ops at H = 2048 (8 chunks of 256 per wave, 1/sqrt(2048)).
// Built with -ffp-contract=off via saber-kbuild EXTRA_FLAGS.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

union Q4G8 { uint4 u4; __bf16 h[8]; };
union Q4G4 { uint2 u2; __bf16 h[4]; };

__device__ __forceinline__ float q4_bf(float x) { return (float)(__bf16)x; }
__device__ __forceinline__ float q4_rsqrt_exact(float v) { return (float)(1.0 / sqrt((double)v)); }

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

#define Q4_PH 2048
#define Q4_PS 4
#define Q4_PW (Q4_PH * Q4_PS)  // 8,192
#define Q4_PEPS 1e-6f
#define Q4_PC (Q4_PH / 256)    // 8 chunks per wave

__device__ __forceinline__ float q4_wave_rr(const float v[Q4_PC][8]) {
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < Q4_PC; ++c)
#pragma unroll
    for (int j = 0; j < 8; ++j) ss = ss + v[c][j] * v[c][j];
  for (int o = 16; o; o >>= 1) ss = ss + __shfl_xor(ss, o);
  return q4_rsqrt_exact(ss / (float)Q4_PH + Q4_PEPS);
}

__device__ __forceinline__ void q4_ld8(const __bf16 *p, float o[8]) {
  Q4G8 v;
  v.u4 = *(const uint4 *)p;
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = (float)v.h[j];
}
__device__ __forceinline__ void q4_st8(__bf16 *p, const float o[8]) {
  Q4G8 v;
#pragma unroll
  for (int j = 0; j < 8; ++j) v.h[j] = (__bf16)o[j];
  *(uint4 *)p = v.u4;
}

template <bool COMBINE>
__device__ __forceinline__ void q4_ple_gate(
    const __bf16 *__restrict__ x, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    const __bf16 *__restrict__ key, const __bf16 *__restrict__ value,
    const __bf16 *__restrict__ wk, const __bf16 *__restrict__ wq, const __bf16 *__restrict__ wc,
    __bf16 *__restrict__ xs, __bf16 *__restrict__ gv, __bf16 *__restrict__ xc) {
  __shared__ __bf16 s_kn[Q4_PW];
  __shared__ __bf16 s_qn[Q4_PW];
  __shared__ float s_gate[Q4_PS];
  const int t = blockIdx.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int s = wave & 3;
  float v[Q4_PC][8];
  if (wave < 4) {
    const __bf16 *src = key + (long)t * Q4_PW + s * Q4_PH;
#pragma unroll
    for (int c = 0; c < Q4_PC; ++c) q4_ld8(src + c * 256 + 8 * lane, v[c]);
  } else {
    const __bf16 *src = x + (long)t * Q4_PW + s * Q4_PH;
    if (COMBINE) {
      const float gain = 2.f * q4_sigmoid((float)inj[(long)t * 4 + s] * 0.25f);
#pragma unroll
      for (int c = 0; c < Q4_PC; ++c) {
        float r[8], b[8];
        q4_ld8(src + c * 256 + 8 * lane, r);
        q4_ld8(blk + (long)t * Q4_PH + c * 256 + 8 * lane, b);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[c][j] = q4_bf(r[j] + b[j] * gain);
        q4_st8(xs + (long)t * Q4_PW + s * Q4_PH + c * 256 + 8 * lane, v[c]);
      }
    } else {
#pragma unroll
      for (int c = 0; c < Q4_PC; ++c) q4_ld8(src + c * 256 + 8 * lane, v[c]);
    }
  }
  {
    const float rr = q4_wave_rr(v);
    const __bf16 *w = (wave < 4 ? wk : wq) + s * Q4_PH;
    __bf16 *dst = (wave < 4 ? s_kn : s_qn) + s * Q4_PH;
#pragma unroll
    for (int c = 0; c < Q4_PC; ++c) {
      float wf[8], o[8];
      q4_ld8(w + c * 256 + 8 * lane, wf);
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = q4_bf((v[c][j] * rr) * (1.f + wf[j]));
      q4_st8(dst + c * 256 + 8 * lane, o);
    }
  }
  __syncthreads();
  if (wave >= 4) return;
  {
    float d = 0.f;
#pragma unroll
    for (int c = 0; c < Q4_PC; ++c) {
      float a[8], b[8];
      q4_ld8(s_kn + s * Q4_PH + c * 256 + 8 * lane, a);
      q4_ld8(s_qn + s * Q4_PH + c * 256 + 8 * lane, b);
#pragma unroll
      for (int j = 0; j < 8; ++j) d = d + q4_bf(a[j] * b[j]);
    }
    for (int o = 16; o; o >>= 1) d = d + __shfl_xor(d, o);
    const float g = q4_bf(d);
    const float g2 = q4_bf(g * (float)(1.0 / 45.254833995939045));  // 1 / sqrt(2048)
    const float mag = q4_bf(sqrtf(fmaxf(fabsf(g2), (float)(__bf16)1e-6f)));
    const float sgn = g2 > 0.f ? 1.f : (g2 < 0.f ? -1.f : 0.f);
    if (lane == 0) s_gate[s] = q4_bf(q4_sigmoid(sgn * mag));
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
  const float gate = s_gate[s];
#pragma unroll
  for (int c = 0; c < Q4_PC; ++c) {
    float val[8];
    q4_ld8(value + (long)t * Q4_PH + c * 256 + 8 * lane, val);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[c][j] = q4_bf(gate * val[j]);
    q4_st8(gv + (long)t * Q4_PW + s * Q4_PH + c * 256 + 8 * lane, v[c]);
  }
  const float rr = q4_wave_rr(v);
  const __bf16 *w = wc + s * Q4_PH;
#pragma unroll
  for (int c = 0; c < Q4_PC; ++c) {
    float wf[8], o[8];
    q4_ld8(w + c * 256 + 8 * lane, wf);
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = q4_bf((v[c][j] * rr) * (1.f + wf[j]));
    q4_st8(xc + (long)t * Q4_PW + s * Q4_PH + c * 256 + 8 * lane, o);
  }
}

extern "C" __global__ __launch_bounds__(256) void q4_ple_gate_x(
    const __bf16 *__restrict__ x, const __bf16 *__restrict__ key, const __bf16 *__restrict__ value,
    const __bf16 *__restrict__ wk, const __bf16 *__restrict__ wq, const __bf16 *__restrict__ wc,
    __bf16 *__restrict__ gv, __bf16 *__restrict__ xc) {
  q4_ple_gate<false>(x, nullptr, nullptr, key, value, wk, wq, wc, nullptr, gv, xc);
}

extern "C" __global__ __launch_bounds__(256) void q4_ple_gate_combine(
    const __bf16 *__restrict__ res, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    const __bf16 *__restrict__ key, const __bf16 *__restrict__ value,
    const __bf16 *__restrict__ wk, const __bf16 *__restrict__ wq, const __bf16 *__restrict__ wc,
    __bf16 *__restrict__ xs, __bf16 *__restrict__ gv, __bf16 *__restrict__ xc) {
  q4_ple_gate<true>(res, blk, inj, key, value, wk, wq, wc, xs, gv, xc);
}

// Dilated short conv (kernel 4, dilation 3) + silu + residual add into 8,192-wide stream.
// grid (m, 4), block 256 (4 x 256 x 8 = 8,192).
extern "C" __global__ __launch_bounds__(256) void q4_ple_conv(
    const __bf16 *__restrict__ xc, const __bf16 *__restrict__ gv, const __bf16 *__restrict__ xs,
    const __bf16 *__restrict__ cw, const int *__restrict__ row_seq,
    const int *__restrict__ seq_row0, const int *__restrict__ seq_rows,
    const __bf16 *__restrict__ st_in, __bf16 *__restrict__ st_out, const int *__restrict__ drop,
    const int *__restrict__ has_init, int hist, __bf16 *__restrict__ out,
    __bf16 *__restrict__ ple) {
  const int t = blockIdx.x;
  const int ch = ((int)blockIdx.y * 256 + (int)threadIdx.x) * 8;
  const int s = row_seq[t];
  const int r = t - seq_row0[s], len = seq_rows[s];
  const int dr = drop[s];
  const bool init = has_init[s] != 0;
  const long sbase = (long)s * hist * Q4_PW;
  float x[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int k = 3 * (3 - j);
    if (r - k >= 0) {
      q4_ld8(xc + (long)(t - k) * Q4_PW + ch, x[j]);
    } else if (init) {
      q4_ld8(st_in + sbase + (long)(hist - dr - (k - r)) * Q4_PW + ch, x[j]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) x[j][e] = 0.f;
    }
  }
  float w[8][4];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    Q4G4 v;
    v.u2 = *(const uint2 *)(cw + (long)(ch + e) * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) w[e][j] = (float)v.h[j];
  }
  float g[8], xv[8], o[8], p[8];
  q4_ld8(gv + (long)t * Q4_PW + ch, g);
  q4_ld8(xs + (long)t * Q4_PW + ch, xv);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float a = w[e][0] * x[0][e];
    a = a + w[e][1] * x[1][e];
    a = a + w[e][2] * x[2][e];
    a = a + w[e][3] * x[3][e];
    const float c = q4_bf(a);
    p[e] = q4_bf(g[e] + q4_bf(q4_silu(c)));
    o[e] = q4_bf(xv[e] + p[e]);
  }
  q4_st8(out + (long)t * Q4_PW + ch, o);
  if (ple != nullptr) q4_st8(ple + (long)t * Q4_PW + ch, p);
  if (r >= len - hist) q4_st8(st_out + sbase + (long)(hist - len + r) * Q4_PW + ch, x[3]);
  if (r == 0) {
    for (int ro = 0; ro < hist - len; ++ro) {
      const int k = hist - len - ro;
      const int src = hist - dr - k;
      float h8[8];
      if (init && src >= 0) q4_ld8(st_in + sbase + (long)src * Q4_PW + ch, h8);
      else {
#pragma unroll
        for (int e = 0; e < 8; ++e) h8[e] = 0.f;
      }
      q4_st8(st_out + sbase + (long)ro * Q4_PW + ch, h8);
    }
  }
}
