// Qwen4-35B-A3B DFlash2 drafter kernels (H = 2048, GQA8 16/2 x 128, causal sliding_window = 2048,
// plain RMSNorm use_gemma_norm = false, full NeoX RoPE head_dim = 128).
// Built with -ffp-contract=off via saber-kbuild EXTRA_FLAGS ("qwen4_").
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

typedef __bf16 bf16x4 __attribute__((ext_vector_type(4)));
union Q4D8 { uint4 u4; __bf16 h[8]; };
union Q4D4 { uint2 u2; __bf16 h[4]; };

__device__ __forceinline__ float q4d_rsqrt(float v) { return (float)(1.0 / sqrt((double)v)); }

// Plain RMSNorm (no 1 + w): out[r, i] = bf16(x[r, i] * rsqrt(mean(x^2) + eps) * w[i]).
// grid (rows), block 256. width must be a multiple of 8 (2048 here).
extern "C" __global__ __launch_bounds__(256) void q4_dflash_rms_bf16(
    const __bf16 *__restrict__ x, const __bf16 *__restrict__ w, __bf16 *__restrict__ out,
    int rows, int width, float eps) {
  const int r = blockIdx.x, tid = threadIdx.x;
  if (r >= rows) return;
  const int nv = width >> 3;
  const __bf16 *xr = x + (long)r * width;
  __bf16 *orow = out + (long)r * width;
  float ss = 0.f;
  for (int g = tid; g < nv; g += 256) {
    Q4D8 v;
    v.u4 = ((const uint4 *)xr)[g];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float f = (float)v.h[j];
      ss = ss + f * f;
    }
  }
  __shared__ float lds[8];
  for (int o = 16; o; o >>= 1) ss = ss + __shfl_xor(ss, o, 32);
  if ((tid & 31) == 0) lds[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
  if (tid < 8) tot = lds[tid];
  if (tid < 32) {
    for (int o = 4; o; o >>= 1) tot = tot + __shfl_xor(tot, o, 32);
    if (tid == 0) lds[0] = q4d_rsqrt(tot / (float)width + eps);
  }
  __syncthreads();
  const float inv = lds[0];
  for (int g = tid; g < nv; g += 256) {
    Q4D8 v, wv, ov;
    v.u4 = ((const uint4 *)xr)[g];
    wv.u4 = ((const uint4 *)w)[g];
#pragma unroll
    for (int j = 0; j < 8; ++j) ov.h[j] = (__bf16)(((float)v.h[j] * inv) * (float)wv.h[j]);
    ((uint4 *)orow)[g] = ov.u4;
  }
}

// Residual add + plain RMSNorm: res_out = bf16(res + x); out = rms(res_out, w).
// grid (rows), block 256.
extern "C" __global__ __launch_bounds__(256) void q4_dflash_add_rms_bf16(
    const __bf16 *__restrict__ x, const __bf16 *__restrict__ res, const __bf16 *__restrict__ w,
    __bf16 *__restrict__ out, __bf16 *__restrict__ res_out, int rows, int width, float eps) {
  const int r = blockIdx.x, tid = threadIdx.x;
  if (r >= rows) return;
  const int nv = width >> 3;
  const __bf16 *xr = x + (long)r * width;
  const __bf16 *rr = res + (long)r * width;
  __bf16 *ro = res_out + (long)r * width;
  __bf16 *orow = out + (long)r * width;
  float ss = 0.f;
  for (int g = tid; g < nv; g += 256) {
    Q4D8 xv, rv, sv;
    xv.u4 = ((const uint4 *)xr)[g];
    rv.u4 = ((const uint4 *)rr)[g];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float s = (float)(__bf16)((float)rv.h[j] + (float)xv.h[j]);
      sv.h[j] = (__bf16)s;
      ss = ss + s * s;
    }
    ((uint4 *)ro)[g] = sv.u4;
  }
  __shared__ float lds[8];
  for (int o = 16; o; o >>= 1) ss = ss + __shfl_xor(ss, o, 32);
  if ((tid & 31) == 0) lds[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.f;
  if (tid < 8) tot = lds[tid];
  if (tid < 32) {
    for (int o = 4; o; o >>= 1) tot = tot + __shfl_xor(tot, o, 32);
    if (tid == 0) lds[0] = q4d_rsqrt(tot / (float)width + eps);
  }
  __syncthreads();
  const float inv = lds[0];
  for (int g = tid; g < nv; g += 256) {
    Q4D8 sv, wv, ov;
    sv.u4 = ((const uint4 *)ro)[g];
    wv.u4 = ((const uint4 *)w)[g];
#pragma unroll
    for (int j = 0; j < 8; ++j) ov.h[j] = (__bf16)(((float)sv.h[j] * inv) * (float)wv.h[j]);
    ((uint4 *)orow)[g] = ov.u4;
  }
}

// Per-head plain RMSNorm + full NeoX RoPE (HD = 128, 32 lanes x 4 elems/lane).
// cos_sin layout: [max_pos, 128] bf16 where [0..64) = cos and [64..128) = sin.
__device__ __forceinline__ void q4d_norm_rope128(
    const __bf16 *src, const __bf16 *w, const __bf16 *cos_sin, long pos, __bf16 *dst, float eps) {
  const int lane = threadIdx.x & 31;
  Q4D4 xv, wv;
  xv.u2 = *(const uint2 *)(src + 4 * lane);
  wv.u2 = *(const uint2 *)(w + 4 * lane);
  float x[4];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[j] = (float)xv.h[j];
    ss = ss + x[j] * x[j];
  }
  for (int o = 16; o; o >>= 1) ss = ss + __shfl_xor(ss, o, 32);
  const float inv = q4d_rsqrt(ss * (1.f / 128.f) + eps);
  float n[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) n[j] = (x[j] * inv) * (float)wv.h[j];
  // NeoX pairs: (i, i + 64) -> partner lane is lane ^ 16.
  float other[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) other[j] = __shfl_xor(n[j], 16, 32);
  const int i0 = (lane & 15) * 4;
  Q4D4 cv, sv, ov;
  cv.u2 = *(const uint2 *)(cos_sin + pos * 128 + i0);
  sv.u2 = *(const uint2 *)(cos_sin + pos * 128 + 64 + i0);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float c = (float)cv.h[j];
    const float s = (float)sv.h[j];
    const float val = lane < 16 ? (n[j] * c - other[j] * s) : (n[j] * c + other[j] * s);
    ov.h[j] = (__bf16)val;
  }
  *(uint2 *)(dst + 4 * lane) = ov.u2;
}

// Split merged [q|k|v] -> Q (norm+rope), K (norm+rope), V (copy).
// grid (rows, nq + 2 * nkv), block 32.
extern "C" __global__ __launch_bounds__(32) void q4_dflash_qk_rope_h128(
    const __bf16 *__restrict__ qkv, const __bf16 *__restrict__ qw, const __bf16 *__restrict__ kw,
    const __bf16 *__restrict__ cos_sin, const long *__restrict__ pos, __bf16 *__restrict__ q_out,
    __bf16 *__restrict__ k_out, __bf16 *__restrict__ v_out, int rows, int nq, int nkv, float eps) {
  const int r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
  if (r >= rows) return;
  const long stride = (long)(nq + 2 * nkv) * 128;
  const __bf16 *row = qkv + (long)r * stride;
  const long p = pos[r];
  if (h < nq) {
    q4d_norm_rope128(row + (long)h * 128, qw, cos_sin, p,
                     q_out + ((long)r * nq + h) * 128, eps);
  } else if (h < nq + nkv) {
    const int kh = h - nq;
    q4d_norm_rope128(row + (long)h * 128, kw, cos_sin, p,
                     k_out + ((long)r * nkv + kh) * 128, eps);
  } else {
    const int vh = h - nq - nkv;
    *(uint2 *)(v_out + ((long)r * nkv + vh) * 128 + 4 * lane) =
        *(const uint2 *)(row + (long)h * 128 + 4 * lane);
  }
}

// Context KV store into sliding-window ring: norm+rope K and copy V at slot = pos[r] % window.
// `qkv` is [rows, (nq + 2*nkv)*128] (we read only the K and V slices at offset nq*128).
// grid (rows, nkv), block 32.
extern "C" __global__ __launch_bounds__(32) void q4_dflash_ctx_kv_store_h128(
    const __bf16 *__restrict__ qkv, const __bf16 *__restrict__ kw,
    const __bf16 *__restrict__ cos_sin, const long *__restrict__ pos,
    __bf16 *__restrict__ k_ring, __bf16 *__restrict__ v_ring, int rows, int nq, int nkv,
    int window, float eps) {
  const int r = blockIdx.x, kh = blockIdx.y, lane = threadIdx.x;
  if (r >= rows || kh >= nkv) return;
  const long stride = (long)(nq + 2 * nkv) * 128;
  const __bf16 *row = qkv + (long)r * stride;
  const long p = pos[r];
  const long slot = p % (long)window;
  q4d_norm_rope128(row + (long)(nq + kh) * 128, kw, cos_sin, p,
                   k_ring + (slot * nkv + kh) * 128, eps);
  *(uint2 *)(v_ring + (slot * nkv + kh) * 128 + 4 * lane) =
      *(const uint2 *)(row + (long)(nq + nkv + kh) * 128 + 4 * lane);
}

// Causal sliding-window GQA attention over context ring [window, nkv, 128] + current block [q_len, nkv, 128].
// Reads `ctx_len = pos_ptr[0]` from device memory so the entire 5-layer DFlash2 forward pass is HIP-Graph capturable.
// One wave per (q_row, q_head). grid (q_len, nq), block 32.
extern "C" __global__ __launch_bounds__(32) void q4_dflash_attn_h128_gqa8_causal(
    const __bf16 *__restrict__ q, const __bf16 *__restrict__ k_ring,
    const __bf16 *__restrict__ v_ring, const __bf16 *__restrict__ k_blk,
    const __bf16 *__restrict__ v_blk, __bf16 *__restrict__ out, const long *__restrict__ pos_ptr,
    int q_len, int nq, int nkv, int window) {
  const int qr = blockIdx.x, qh = blockIdx.y, lane = threadIdx.x;
  if (qr >= q_len || qh >= nq) return;
  const long ctx_len = pos_ptr[0];
  const int kvh = qh / (nq / nkv);
  const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
  Q4D4 qv;
  qv.u2 = *(const uint2 *)(q + ((long)qr * nq + qh) * 128 + 4 * lane);
  float qf[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) qf[j] = (float)qv.h[j] * scale;

  const long q_pos = ctx_len + qr;
  const long win_start = q_pos + 1 > (long)window ? q_pos + 1 - (long)window : 0;

  float m_max = -1e30f;
  float l_sum = 0.f;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};

  // Context keys: [win_start .. ctx_len)
  for (long kp = win_start; kp < ctx_len; ++kp) {
    const long slot = kp % (long)window;
    Q4D4 kv, vv;
    kv.u2 = *(const uint2 *)(k_ring + (slot * nkv + kvh) * 128 + 4 * lane);
    vv.u2 = *(const uint2 *)(v_ring + (slot * nkv + kvh) * 128 + 4 * lane);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) dot = dot + qf[j] * (float)kv.h[j];
    for (int o = 16; o; o >>= 1) dot = dot + __shfl_xor(dot, o, 32);
    const float new_m = fmaxf(m_max, dot);
    const float alpha = expf(m_max - new_m);
    const float p = expf(dot - new_m);
    l_sum = l_sum * alpha + p;
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = acc[j] * alpha + p * (float)vv.h[j];
    m_max = new_m;
  }

  // Causal block keys: [0 ..= qr]
  for (int br = 0; br <= qr; ++br) {
    Q4D4 kv, vv;
    kv.u2 = *(const uint2 *)(k_blk + ((long)br * nkv + kvh) * 128 + 4 * lane);
    vv.u2 = *(const uint2 *)(v_blk + ((long)br * nkv + kvh) * 128 + 4 * lane);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) dot = dot + qf[j] * (float)kv.h[j];
    for (int o = 16; o; o >>= 1) dot = dot + __shfl_xor(dot, o, 32);
    const float new_m = fmaxf(m_max, dot);
    const float alpha = expf(m_max - new_m);
    const float p = expf(dot - new_m);
    l_sum = l_sum * alpha + p;
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = acc[j] * alpha + p * (float)vv.h[j];
    m_max = new_m;
  }

  const float inv_l = 1.f / l_sum;
  Q4D4 ov;
#pragma unroll
  for (int j = 0; j < 4; ++j) ov.h[j] = (__bf16)(acc[j] * inv_l);
  *(uint2 *)(out + ((long)qr * nq + qh) * 128 + 4 * lane) = ov.u2;
}

// Fast 8-wave split-K causal sliding-window GQA8 attention for DFlash2 (block 256 = 8 waves/WG,
// grid (q_len, nq) = 128 WGs = 1,024 waves across 64 CUs). Uses hardware `v_exp_f32` (`exp2f`
// with log2(e) folded into Q), power-of-2 ring masking, lazy rescale (skipping `acc * alpha`
// whenever `dot <= m_max`), and 8-wave LDS reduction.
extern "C" __global__ __launch_bounds__(256) void q4_dflash_attn_h128_gqa8_causal_w8(
    const __bf16 *__restrict__ q, const __bf16 *__restrict__ k_ring,
    const __bf16 *__restrict__ v_ring, const __bf16 *__restrict__ k_blk,
    const __bf16 *__restrict__ v_blk, __bf16 *__restrict__ out, const long *__restrict__ pos_ptr,
    int q_len, int nq, int nkv, int window) {
  const int qr = blockIdx.x, qh = blockIdx.y;
  if (qr >= q_len || qh >= nq) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const long ctx_len = pos_ptr[0];
  const int kvh = qh / (nq / nkv);
  // 1 / sqrt(128) * log2(e)
  const float scale_l2 = 0.08838834764831845f * 1.4426950408889634f;
  Q4D4 qv;
  qv.u2 = *(const uint2 *)(q + ((long)qr * nq + qh) * 128 + 4 * lane);
  float qf[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) qf[j] = (float)qv.h[j] * scale_l2;

  const long q_pos = ctx_len + qr;
  const long win_start = q_pos + 1 > (long)window ? q_pos + 1 - (long)window : 0;
  const long win_mask = ((window & (window - 1)) == 0) ? (long)(window - 1) : -1L;

  float m_max = -1e30f;
  float l_sum = 0.f;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};

  // Context keys: wave-strided by 8 across [win_start .. ctx_len), unrolled x2 for load overlap.
  long kp = win_start + wave;
  const long kvh_off = (long)kvh * 128 + 4 * lane;
  const long slot_stride = (long)nkv * 128;
  for (; kp + 8 < ctx_len; kp += 16) {
    const long s0 = win_mask >= 0 ? (kp & win_mask) : (kp % (long)window);
    const long s1 = win_mask >= 0 ? ((kp + 8) & win_mask) : ((kp + 8) % (long)window);
    Q4D4 k0, v0, k1, v1;
    k0.u2 = *(const uint2 *)(k_ring + s0 * slot_stride + kvh_off);
    v0.u2 = *(const uint2 *)(v_ring + s0 * slot_stride + kvh_off);
    k1.u2 = *(const uint2 *)(k_ring + s1 * slot_stride + kvh_off);
    v1.u2 = *(const uint2 *)(v_ring + s1 * slot_stride + kvh_off);

    float d0 = 0.f, d1 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      d0 = d0 + qf[j] * (float)k0.h[j];
      d1 = d1 + qf[j] * (float)k1.h[j];
    }
    for (int o = 16; o; o >>= 1) {
      d0 = d0 + __shfl_xor(d0, o, 32);
      d1 = d1 + __shfl_xor(d1, o, 32);
    }
    const float pair_m = fmaxf(d0, d1);
    if (pair_m > m_max) {
      const float alpha = __builtin_amdgcn_exp2f(m_max - pair_m);
      const float p0 = __builtin_amdgcn_exp2f(d0 - pair_m);
      const float p1 = __builtin_amdgcn_exp2f(d1 - pair_m);
      l_sum = l_sum * alpha + (p0 + p1);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[j] = acc[j] * alpha + p0 * (float)v0.h[j] + p1 * (float)v1.h[j];
      m_max = pair_m;
    } else {
      const float p0 = __builtin_amdgcn_exp2f(d0 - m_max);
      const float p1 = __builtin_amdgcn_exp2f(d1 - m_max);
      l_sum = l_sum + (p0 + p1);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[j] = acc[j] + p0 * (float)v0.h[j] + p1 * (float)v1.h[j];
    }
  }
  if (kp < ctx_len) {
    const long s0 = win_mask >= 0 ? (kp & win_mask) : (kp % (long)window);
    Q4D4 kv, vv;
    kv.u2 = *(const uint2 *)(k_ring + s0 * slot_stride + kvh_off);
    vv.u2 = *(const uint2 *)(v_ring + s0 * slot_stride + kvh_off);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) dot = dot + qf[j] * (float)kv.h[j];
    for (int o = 16; o; o >>= 1) dot = dot + __shfl_xor(dot, o, 32);
    if (dot > m_max) {
      const float alpha = __builtin_amdgcn_exp2f(m_max - dot);
      l_sum = l_sum * alpha + 1.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j] = acc[j] * alpha + (float)vv.h[j];
      m_max = dot;
    } else {
      const float p = __builtin_amdgcn_exp2f(dot - m_max);
      l_sum = l_sum + p;
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j] = acc[j] + p * (float)vv.h[j];
    }
  }

  // Causal block keys [0 ..= qr]: wave 0 handles all <= 8 block keys.
  if (wave == 0) {
    for (int br = 0; br <= qr; ++br) {
      Q4D4 kv, vv;
      kv.u2 = *(const uint2 *)(k_blk + (long)br * slot_stride + kvh_off);
      vv.u2 = *(const uint2 *)(v_blk + (long)br * slot_stride + kvh_off);
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) dot = dot + qf[j] * (float)kv.h[j];
      for (int o = 16; o; o >>= 1) dot = dot + __shfl_xor(dot, o, 32);
      if (dot > m_max) {
        const float alpha = __builtin_amdgcn_exp2f(m_max - dot);
        l_sum = l_sum * alpha + 1.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = acc[j] * alpha + (float)vv.h[j];
        m_max = dot;
      } else {
        const float p = __builtin_amdgcn_exp2f(dot - m_max);
        l_sum = l_sum + p;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = acc[j] + p * (float)vv.h[j];
      }
    }
  }

  __shared__ float sm_m[8];
  __shared__ float sm_l[8];
  __shared__ float sm_acc[8][128];
  if (lane == 0) {
    sm_m[wave] = m_max;
    sm_l[wave] = l_sum;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) sm_acc[wave][4 * lane + j] = acc[j];
  __syncthreads();

  if (wave == 0) {
    float gmax = sm_m[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) gmax = fmaxf(gmax, sm_m[w]);
    float gl = 0.f;
    float oacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float lw = sm_l[w];
      if (lw > 0.f) {
        const float s = __builtin_amdgcn_exp2f(sm_m[w] - gmax);
        gl = gl + lw * s;
#pragma unroll
        for (int j = 0; j < 4; ++j) oacc[j] = oacc[j] + sm_acc[w][4 * lane + j] * s;
      }
    }
    const float inv_l = 1.f / gl;
    Q4D4 ov;
#pragma unroll
    for (int j = 0; j < 4; ++j) ov.h[j] = (__bf16)(oacc[j] * inv_l);
    *(uint2 *)(out + ((long)qr * nq + qh) * 128 + 4 * lane) = ov.u2;
  }
}

// SwiGLU over merged [rows, 2 * inter] bf16 -> [rows, inter] bf16.
// grid (ceil(rows * inter / 256)), block 256.
extern "C" __global__ __launch_bounds__(256) void q4_dflash_swiglu_bf16(
    const __bf16 *__restrict__ gu, __bf16 *__restrict__ out, int rows, int inter) {
  const long idx = (long)blockIdx.x * 256 + threadIdx.x;
  if (idx >= (long)rows * inter) return;
  const long r = idx / inter, c = idx - r * inter;
  const float g = (float)gu[r * 2 * inter + c];
  const float u = (float)gu[r * 2 * inter + inter + c];
  const float sg = g / (1.f + expf(-g));
  out[idx] = (__bf16)(sg * u);
}

// Per-row BF16 -> E4M3 + FP32 scale (amax / 448) activation quantizer for W4A8 lm_head.
// grid (rows), block 256. width must be a multiple of 8 (e.g. H=2048).
extern "C" __global__ __launch_bounds__(256) void q4_dflash_act_quant_bf16(
    const __bf16 *__restrict__ x, unsigned char *__restrict__ q, float *__restrict__ scale,
    int width) {
  __shared__ float sm[8];
  const int r = blockIdx.x, tid = threadIdx.x;
  const __bf16 *xr = x + (long)r * width;
  unsigned char *qr = q + (long)r * width;
  float mx = 0.f;
  for (int i = tid; i < width; i += 256) mx = fmaxf(mx, fabsf((float)xr[i]));
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  float amax = sm[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) amax = fmaxf(amax, sm[w]);
  const float s = fmaxf(amax / 448.f, 1e-12f);
  const float rs = 1.f / s;
  if (tid == 0) scale[r] = s;
  for (int c = tid * 2; c < width; c += 512) {
    const float a = fminf(fmaxf((float)xr[c] * rs, -448.f), 448.f);
    const float b = fminf(fmaxf((float)xr[c + 1] * rs, -448.f), 448.f);
    const unsigned packed = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    qr[c] = (unsigned char)(packed & 0xffu);
    qr[c + 1] = (unsigned char)((packed >> 8) & 0xffu);
  }
}
