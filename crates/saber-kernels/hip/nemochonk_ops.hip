// NemoChonk-Nano-95B-A7B-Preview (Mistral 5) native FITQ gfx1201 (RDNA 4 Wave32) kernels.
// Built with -ffp-contract=off (saber-kbuild EXTRA_FLAGS "nemochonk_").
// FITQ format provenance: FORMAT.md 1.0 (Morrowmake, Apache-2.0).

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

using u32 = unsigned int;
using u64 = unsigned long long;
using u16 = unsigned short;
using u8 = unsigned char;

__device__ __forceinline__ float bf16f(u16 b) {
  return __uint_as_float((u32)b << 16);
}

__device__ __forceinline__ u16 bf16_rne(float f) {
  u32 u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (u16)(u >> 16);
}

__device__ __forceinline__ float sign_bit(const u8* __restrict__ bits, int i) {
  return ((bits[i >> 3] >> (i & 7)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor(v, off, 32));
  }
  return v;
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

// Exact NemoChonk squared-ReLU with tanh clamp (llama.cpp build_relu_clamp + ggml_sqr):
// y = max(0, limit * tanh(x / limit)); return y * y;
__device__ __forceinline__ float sqrelu_clamp_f32(float x, float limit) {
  float y = (limit > 0.0f) ? (limit * tanhf(x / limit)) : x;
  y = fmaxf(y, 0.0f);
  return y * y;
}

// In-place Sylvester FWHT on shared memory sm[0..len-1], len in {128, 256, 512, 1024},
// using blockDim.x threads (128 or 256).
__device__ __forceinline__ void fwht_smem(float* sm, int len, int tid, int nthreads) {
  const int half_n = len >> 1;
  for (int h = 1; h < len; h <<= 1) {
    for (int pair = tid; pair < half_n; pair += nthreads) {
      const int block_i = (pair / h) * (h << 1);
      const int j = pair % h;
      const int idx0 = block_i + j;
      const int idx1 = idx0 + h;
      const float a = sm[idx0];
      const float b = sm[idx1];
      sm[idx0] = a + b;
      sm[idx1] = a - b;
    }
    __syncthreads();
  }
}

// Exact FITQ split-trellis decode constants (FORMAT.md §6.3, bit-identical to fitq.rs).
__device__ __forceinline__ u32 sp_k0(int ph) {
  return ph == 0 ? 0xA4B0A0D3u : ph == 1 ? 0x56A38BFBu : ph == 2 ? 0x67BC822Du : 0xED744423u;
}
__device__ __forceinline__ u32 sp_k1(int ph) {
  return ph == 0 ? 0xCA260199u : ph == 1 ? 0xE0A3BAE7u : ph == 2 ? 0x30541CA5u : 0x6764AA37u;
}

// Decode 4 quantized bytes at step t in 0..64 of a 256-value FITQ t4 ring (32 u32 words).
__device__ __forceinline__ u32 decode_t4_step(const u32* __restrict__ words, int t) {
  const int start = ((t + 1) * 8 + 512 - 32) & 511;
  const int wi = start >> 5;
  const int bi = start & 31;
  const u32 hi = words[wi];
  const u32 lo = words[(wi + 1) & 15];
  const u32 x = (bi == 0) ? hi : ((hi << bi) | (lo >> (32 - bi)));
  const int ph = t & 3;
  const u32 a = x * sp_k0(ph);
  const u32 b = x * sp_k1(ph);
  const u32 cc = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
  const u32 f = (words[16 + (t >> 2)] >> (2 * ph)) & 0x03030303u;
  return cc + (f << 2);
}

// Decode 4 quantized bytes at step t in 0..64 of a 256-value FITQ t3p5 ring (28 u32 words).
__device__ __forceinline__ u32 decode_t3p5_step(const u32* __restrict__ words, int t) {
  const int start = ((t + 1) * 6 + 384 - 24) % 384;
  const int wi = start >> 5;
  const int bi = start & 31;
  const u64 hi = (u64)words[wi];
  const u64 lo = (u64)words[(wi + 1) % 12];
  const u32 x = (u32)(((hi << 32) | lo) >> (40 - bi)) & 0x00FFFFFFu;
  const int ph = t & 3;
  const u32 a = x * sp_k0(ph);
  const u32 cc = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
  const u32 f = (words[12 + (t >> 2)] >> (2 * ph)) & 0x03030303u;
  return cc + (f << 2);
}

__device__ __forceinline__ u32 float_to_sortable_u32(float f) {
  u32 u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

}  // namespace

// -----------------------------------------------------------------------------
// 1. Wide residual (3 streams) & basic elementwise / norm kernels
// -----------------------------------------------------------------------------

// Repeat embed[M, D] into streams[M, 3, D].
extern "C" __global__ __launch_bounds__(256) void nc_wide_init_bf16(
    const u16* __restrict__ embed, u16* __restrict__ streams, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * D;
  if (idx >= total) return;
  const int t = idx / D;
  const int d = idx % D;
  const u16 v = embed[idx];
  const size_t base = (size_t)t * 3 * D + d;
  streams[base] = v;
  streams[base + D] = v;
  streams[base + 2 * D] = v;
}

// Read weighted sum of 3 streams + RMSNorm -> out[M, D].
// Grid: (M, 1, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_wide_read_rms_bf16(
    const u16* __restrict__ streams, float w0, float w1, float w2,
    const u16* __restrict__ norm_w, u16* __restrict__ out, int M, int D, float eps) {
  const int t = blockIdx.x;
  if (t >= M) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm[8];

  const u16* s0 = streams + (size_t)t * 3 * D;
  const u16* s1 = s0 + D;
  const u16* s2 = s1 + D;

  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    const float x = w0 * bf16f(s0[d]) + w1 * bf16f(s1[d]) + w2 * bf16f(s2[d]);
    ss += x * x;
  }
  ss = wave_sum(ss);
  if (lane == 0) sm[wave] = ss;
  __syncthreads();
  float tot = 0.0f;
  if (wave == 0) {
    tot = (lane < 8) ? sm[lane] : 0.0f;
    tot = wave_sum(tot);
    if (lane == 0) sm[0] = rsqrtf(tot / (float)D + eps);
  }
  __syncthreads();
  const float inv = sm[0];

  u16* dst = out + (size_t)t * D;
  for (int d = tid; d < D; d += 256) {
    const float x = w0 * bf16f(s0[d]) + w1 * bf16f(s1[d]) + w2 * bf16f(s2[d]);
    dst[d] = bf16_rne(x * inv * bf16f(norm_w[d]));
  }
}

// In-place diagonal wide residual write: streams[t,s,d] = r_s * streams[t,s,d] + w_s * update[t,d].
extern "C" __global__ __launch_bounds__(256) void nc_wide_write_bf16(
    u16* __restrict__ streams, const u16* __restrict__ update,
    float r0, float r1, float r2, float w0, float w1, float w2, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * D;
  if (idx >= total) return;
  const int t = idx / D;
  const int d = idx % D;
  const float u = bf16f(update[idx]);
  u16* base = streams + (size_t)t * 3 * D + d;
  base[0] = bf16_rne(r0 * bf16f(base[0]) + w0 * u);
  base[D] = bf16_rne(r1 * bf16f(base[D]) + w1 * u);
  base[2 * D] = bf16_rne(r2 * bf16f(base[2 * D]) + w2 * u);
}

// RMSNorm from F32 input -> BF16 output (for MoE routed_expert_norm [M, 768]).
// Grid: (M, 1, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_rmsnorm_f32_to_bf16(
    const float* __restrict__ x, const u16* __restrict__ norm_w,
    u16* __restrict__ out, int M, int D, float eps) {
  const int t = blockIdx.x;
  if (t >= M) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm[8];

  const float* src = x + (size_t)t * D;
  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    const float v = src[d];
    ss += v * v;
  }
  ss = wave_sum(ss);
  if (lane == 0) sm[wave] = ss;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot = wave_sum(tot);
    if (lane == 0) sm[0] = rsqrtf(tot / (float)D + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  u16* dst = out + (size_t)t * D;
  for (int d = tid; d < D; d += 256) {
    dst[d] = bf16_rne(src[d] * inv * bf16f(norm_w[d]));
  }
}

// LayerNorm BF16 -> BF16 (used for DSA indexer k_norm [128] and q_input_norm [3072]).
// Grid: (M, 1, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_layernorm_bf16(
    const u16* __restrict__ x, const u16* __restrict__ w, const u16* __restrict__ b,
    u16* __restrict__ out, int M, int D, float eps) {
  const int t = blockIdx.x;
  if (t >= M) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm[8];

  const u16* src = x + (size_t)t * D;
  float sum = 0.0f;
  for (int d = tid; d < D; d += 256) sum += bf16f(src[d]);
  sum = wave_sum(sum);
  if (lane == 0) sm[wave] = sum;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot = wave_sum(tot);
    if (lane == 0) sm[0] = tot / (float)D;
  }
  __syncthreads();
  const float mean = sm[0];

  float var = 0.0f;
  for (int d = tid; d < D; d += 256) {
    const float diff = bf16f(src[d]) - mean;
    var += diff * diff;
  }
  var = wave_sum(var);
  if (lane == 0) sm[wave] = var;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot = wave_sum(tot);
    if (lane == 0) sm[0] = rsqrtf(tot / (float)D + eps);
  }
  __syncthreads();
  const float inv = sm[0];

  u16* dst = out + (size_t)t * D;
  for (int d = tid; d < D; d += 256) {
    const float v = (bf16f(src[d]) - mean) * inv * bf16f(w[d]) + bf16f(b[d]);
    dst[d] = bf16_rne(v);
  }
}

extern "C" __global__ __launch_bounds__(256) void nc_bf16_add_bf16(
    const u16* __restrict__ a, const u16* __restrict__ b, u16* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = bf16_rne(bf16f(a[i]) + bf16f(b[i]));
}

extern "C" __global__ __launch_bounds__(256) void nc_f32_add_inplace(
    float* __restrict__ dst, const float* __restrict__ src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] += src[i];
}

// -----------------------------------------------------------------------------
// 2. FITQ Hadamard transforms & native plain8 / BF16 GEMMs
// -----------------------------------------------------------------------------

// Input transform: out_f32 = H_{rot_in}(s_in * x_bf16), rot_in in {128, 256, 512, 1024}.
// Grid: (K / rot_in, M, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_had_sign_in_f32(
    const u16* __restrict__ x_bf16, const u8* __restrict__ in_signs,
    float* __restrict__ out_f32, int M, int K, int rot_in) {
  __shared__ float sm[1024];
  const int blk = blockIdx.x;
  const int t = blockIdx.y;
  if (t >= M) return;
  const int base = blk * rot_in;
  const int tid = threadIdx.x;
  const u16* src = x_bf16 + (size_t)t * K + base;
  for (int i = tid; i < rot_in; i += 256) {
    sm[i] = bf16f(src[i]) * sign_bit(in_signs, base + i);
  }
  __syncthreads();
  fwht_smem(sm, rot_in, tid, 256);
  const float inv = rsqrtf((float)rot_in);
  float* dst = out_f32 + (size_t)t * K + base;
  for (int i = tid; i < rot_in; i += 256) {
    dst[i] = sm[i] * inv;
  }
}

// Output transform: out_bf16 = act?(s_out * H_{rot_out}(y_f32)), rot_out in {128, 256}.
// If act_clamp > 0.f, applies sqrelu_clamp_f32(val, act_clamp).
// Grid: (N / rot_out, M, 1), Block: 128.
extern "C" __global__ __launch_bounds__(128) void nc_had_sign_out_bf16(
    const float* __restrict__ y_f32, const u8* __restrict__ out_signs,
    u16* __restrict__ out_bf16, int M, int N, int rot_out, float act_clamp) {
  __shared__ float sm[256];
  const int blk = blockIdx.x;
  const int t = blockIdx.y;
  if (t >= M) return;
  const int base = blk * rot_out;
  const int tid = threadIdx.x;
  const float* src = y_f32 + (size_t)t * N + base;
  for (int i = tid; i < rot_out; i += 128) {
    sm[i] = src[i];
  }
  __syncthreads();
  fwht_smem(sm, rot_out, tid, 128);
  const float inv = rsqrtf((float)rot_out);
  u16* dst = out_bf16 + (size_t)t * N + base;
  for (int i = tid; i < rot_out; i += 128) {
    float v = sm[i] * inv * sign_bit(out_signs, base + i);
    if (act_clamp > 0.0f) {
      v = sqrelu_clamp_f32(v, act_clamp);
    }
    dst[i] = bf16_rne(v);
  }
}

// Native FITQ plain8 GEMM: y_f32[t, n] = s_row[n] * sum_k x_f32[t, k] * (float(w_u8[n, k]) - 128.0f).
// Grid: (ceil(N / 8), ceil(M / 4), 1), Block: 256 (8 waves, 1 row/wave, TM=4 tokens/block).
// Requires K % 16 == 0.
extern "C" __global__ __launch_bounds__(256) void nc_plain8_gemm_f32(
    const float* __restrict__ x_f32, const u8* __restrict__ w_u8,
    const _Float16* __restrict__ s_row, float* __restrict__ y_f32,
    int M, int N, int K) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n = blockIdx.x * 8 + wave;
  if (n >= N) return;
  const int t0 = blockIdx.y * 4;
  const int tm_cnt = min(4, M - t0);
  if (tm_cnt <= 0) return;

  const u8* w_row = w_u8 + (size_t)n * K;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  // Each wave step covers 512 elements (16 u8 per lane).
  int k = lane * 16;
  for (; k + 15 < K; k += 512) {
    const uint4 w4 = *reinterpret_cast<const uint4*>(w_row + k);
    const u32 ws[4] = {w4.x, w4.y, w4.z, w4.w};
    float wf[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const u32 word = ws[i];
      wf[4 * i + 0] = (float)(word & 0xFFu) - 128.0f;
      wf[4 * i + 1] = (float)((word >> 8) & 0xFFu) - 128.0f;
      wf[4 * i + 2] = (float)((word >> 16) & 0xFFu) - 128.0f;
      wf[4 * i + 3] = (float)((word >> 24) & 0xFFu) - 128.0f;
    }
    const float* x0 = x_f32 + (size_t)t0 * K + k;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc0 += x0[i] * wf[i];
    if (tm_cnt > 1) {
      const float* x1 = x0 + K;
#pragma unroll
      for (int i = 0; i < 16; ++i) acc1 += x1[i] * wf[i];
    }
    if (tm_cnt > 2) {
      const float* x2 = x0 + 2 * K;
#pragma unroll
      for (int i = 0; i < 16; ++i) acc2 += x2[i] * wf[i];
    }
    if (tm_cnt > 3) {
      const float* x3 = x0 + 3 * K;
#pragma unroll
      for (int i = 0; i < 16; ++i) acc3 += x3[i] * wf[i];
    }
  }

  acc0 = wave_sum(acc0);
  if (tm_cnt > 1) acc1 = wave_sum(acc1);
  if (tm_cnt > 2) acc2 = wave_sum(acc2);
  if (tm_cnt > 3) acc3 = wave_sum(acc3);

  if (lane == 0) {
    const float sc = (float)s_row[n];
    y_f32[(size_t)t0 * N + n] = acc0 * sc;
    if (tm_cnt > 1) y_f32[(size_t)(t0 + 1) * N + n] = acc1 * sc;
    if (tm_cnt > 2) y_f32[(size_t)(t0 + 2) * N + n] = acc2 * sc;
    if (tm_cnt > 3) y_f32[(size_t)(t0 + 3) * N + n] = acc3 * sc;
  }
}

// Exact BF16 GEMM -> BF16 or F32 output (tiled TM=4, Wave32 coalesced uint4 loads).
// Grid: (ceil(N / 8), ceil(M / 4), 1), Block: 256. Requires K % 8 == 0.
extern "C" __global__ __launch_bounds__(256) void nc_bf16_gemm_bf16(
    const u16* __restrict__ x_bf16, const u16* __restrict__ w_bf16,
    u16* __restrict__ y_bf16, int M, int N, int K) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n = blockIdx.x * 8 + wave;
  if (n >= N) return;
  const int t0 = blockIdx.y * 4;
  const int tm_cnt = min(4, M - t0);
  if (tm_cnt <= 0) return;

  const u16* w_row = w_bf16 + (size_t)n * K;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int k = lane * 8; k + 7 < K; k += 256) {
    const uint4 w4 = *reinterpret_cast<const uint4*>(w_row + k);
    const u32 ws[4] = {w4.x, w4.y, w4.z, w4.w};
    float wf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wf[2 * i + 0] = bf16f((u16)(ws[i] & 0xFFFFu));
      wf[2 * i + 1] = bf16f((u16)(ws[i] >> 16));
    }
    const u16* x0 = x_bf16 + (size_t)t0 * K + k;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc0 += bf16f(x0[i]) * wf[i];
    if (tm_cnt > 1) {
      const u16* x1 = x0 + K;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc1 += bf16f(x1[i]) * wf[i];
    }
    if (tm_cnt > 2) {
      const u16* x2 = x0 + 2 * K;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc2 += bf16f(x2[i]) * wf[i];
    }
    if (tm_cnt > 3) {
      const u16* x3 = x0 + 3 * K;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc3 += bf16f(x3[i]) * wf[i];
    }
  }

  acc0 = wave_sum(acc0);
  if (tm_cnt > 1) acc1 = wave_sum(acc1);
  if (tm_cnt > 2) acc2 = wave_sum(acc2);
  if (tm_cnt > 3) acc3 = wave_sum(acc3);

  if (lane == 0) {
    y_bf16[(size_t)t0 * N + n] = bf16_rne(acc0);
    if (tm_cnt > 1) y_bf16[(size_t)(t0 + 1) * N + n] = bf16_rne(acc1);
    if (tm_cnt > 2) y_bf16[(size_t)(t0 + 2) * N + n] = bf16_rne(acc2);
    if (tm_cnt > 3) y_bf16[(size_t)(t0 + 3) * N + n] = bf16_rne(acc3);
  }
}

extern "C" __global__ __launch_bounds__(256) void nc_bf16_gemm_f32(
    const u16* __restrict__ x_bf16, const u16* __restrict__ w_bf16,
    float* __restrict__ y_f32, int M, int N, int K, float scale) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n = blockIdx.x * 8 + wave;
  if (n >= N) return;
  const int t0 = blockIdx.y * 4;
  const int tm_cnt = min(4, M - t0);
  if (tm_cnt <= 0) return;

  const u16* w_row = w_bf16 + (size_t)n * K;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int k = lane * 8; k + 7 < K; k += 256) {
    const uint4 w4 = *reinterpret_cast<const uint4*>(w_row + k);
    const u32 ws[4] = {w4.x, w4.y, w4.z, w4.w};
    float wf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wf[2 * i + 0] = bf16f((u16)(ws[i] & 0xFFFFu));
      wf[2 * i + 1] = bf16f((u16)(ws[i] >> 16));
    }
    const u16* x0 = x_bf16 + (size_t)t0 * K + k;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc0 += bf16f(x0[i]) * wf[i];
    if (tm_cnt > 1) {
      const u16* x1 = x0 + K;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc1 += bf16f(x1[i]) * wf[i];
    }
    if (tm_cnt > 2) {
      const u16* x2 = x0 + 2 * K;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc2 += bf16f(x2[i]) * wf[i];
    }
    if (tm_cnt > 3) {
      const u16* x3 = x0 + 3 * K;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc3 += bf16f(x3[i]) * wf[i];
    }
  }

  acc0 = wave_sum(acc0);
  if (tm_cnt > 1) acc1 = wave_sum(acc1);
  if (tm_cnt > 2) acc2 = wave_sum(acc2);
  if (tm_cnt > 3) acc3 = wave_sum(acc3);

  if (lane == 0) {
    y_f32[(size_t)t0 * N + n] = acc0 * scale;
    if (tm_cnt > 1) y_f32[(size_t)(t0 + 1) * N + n] = acc1 * scale;
    if (tm_cnt > 2) y_f32[(size_t)(t0 + 2) * N + n] = acc2 * scale;
    if (tm_cnt > 3) y_f32[(size_t)(t0 + 3) * N + n] = acc3 * scale;
  }
}

// -----------------------------------------------------------------------------
// 3. GDP (Gated Delta Product, h=24, d=128, v=64, r=3 Householder, conv_k=4)
// -----------------------------------------------------------------------------

// Causal depthwise conv1d (k=4) + SiLU + state update for one channel stream of width C.
// conv_state: [3, C] BF16 (slot 0 = t-3, slot 1 = t-2, slot 2 = t-1).
// conv_w: [C, 4] BF16.
// Grid: (ceil(C / 256), 1, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_gdp_conv_silu_bf16(
    const u16* __restrict__ x, u16* __restrict__ conv_state,
    const u16* __restrict__ conv_w, u16* __restrict__ out, int M, int C) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;

  float s0 = bf16f(conv_state[c]);
  float s1 = bf16f(conv_state[C + c]);
  float s2 = bf16f(conv_state[2 * C + c]);

  const u16* wp = conv_w + (size_t)c * 4;
  const float w0 = bf16f(wp[0]);
  const float w1 = bf16f(wp[1]);
  const float w2 = bf16f(wp[2]);
  const float w3 = bf16f(wp[3]);

  for (int t = 0; t < M; ++t) {
    const float s3 = bf16f(x[(size_t)t * C + c]);
    const float y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    out[(size_t)t * C + c] = bf16_rne(silu_f32(y));
    s0 = s1;
    s1 = s2;
    s2 = s3;
  }

  conv_state[c] = bf16_rne(s0);
  conv_state[C + c] = bf16_rne(s1);
  conv_state[2 * C + c] = bf16_rne(s2);
}

// Fused register-resident 3-Householder GDP recurrence + Mamba2 SiLU gate + per-head RMSNorm.
// Raw Mistral layout:
//   q: [M, 24, 128] BF16
//   k: [M, 24, 3, 128] BF16
//   v: [M, 24, 3, 64] BF16
//   gate: [M, 24, 64] BF16
//   decay_raw: [M, 24] F32
//   beta_raw: [M, 24, 3] F32
//   a_neg_exp: [24] F32  (= -exp(A_log))
//   dt_bias: [24] F32
//   o_norm: [24, 64] BF16
//   state: [24, 128, 64] F32  (in-place)
//   out: [M, 24, 64] BF16
// Grid: (24, 1, 1), Block: 256 (8 waves = 4 d-stripes x 2 v-halves of 32).
extern "C" __global__ __launch_bounds__(256) void nc_gdp_recur_bf16(
    const u16* __restrict__ q, const u16* __restrict__ k, const u16* __restrict__ v,
    const u16* __restrict__ gate, const float* __restrict__ decay_raw,
    const float* __restrict__ beta_raw, const float* __restrict__ a_neg_exp,
    const float* __restrict__ dt_bias, const u16* __restrict__ o_norm,
    float* __restrict__ state, u16* __restrict__ out,
    int M, float decay_min, float rms_eps) {
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int d_stripe = wave >> 1;  // 0..3 -> d = d_stripe*32 .. d_stripe*32+31
  const int v_col = ((wave & 1) << 5) + lane;  // 0..63
  const int d0 = d_stripe * 32;

  __shared__ float sq[128];
  __shared__ float sk[128];
  __shared__ float red[4][64];
  __shared__ float o_buf[64];
  __shared__ float sh_norm;

  // Load state S[h, d0..d0+31, v_col] into 32 registers once for the whole M-token chunk.
  float* sh = state + (size_t)h * 128 * 64;
  float s[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    s[i] = sh[(d0 + i) * 64 + v_col];
  }

  const float a_h = a_neg_exp[h];
  const float dt_b = dt_bias[h];

  for (int t = 0; t < M; ++t) {
    // 1. L2-normalize q[t, h, 0..127] into sq[0..127] (eps = 1e-6).
    if (tid < 128) {
      const float qv = bf16f(q[((size_t)t * 24 + h) * 128 + tid]);
      sq[tid] = qv;
    }
    __syncthreads();
    if (wave < 4) {
      const float qv = sq[tid];
      float ss = wave_sum(qv * qv);
      if (lane == 0) red[wave][0] = ss;
    }
    __syncthreads();
    if (tid == 0) {
      const float tot = red[0][0] + red[1][0] + red[2][0] + red[3][0];
      sh_norm = rsqrtf(tot + 1e-6f);
    }
    __syncthreads();
    if (tid < 128) {
      sq[tid] *= sh_norm;
    }

    // 2. Apply decay exp(g_h) once before the 3 Householder updates.
    float g = softplus_f32(decay_raw[(size_t)t * 24 + h] + dt_b) * a_h;
    if (decay_min < 0.0f) {
      g = fminf(fmaxf(g, decay_min), 0.0f);
    }
    const float decay = expf(g);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      s[i] *= decay;
    }

    // 3. Three sequential Householder rank-1 delta updates (u = 0, 1, 2).
    for (int u = 0; u < 3; ++u) {
      const size_t hu = ((size_t)t * 24 + h) * 3 + u;
      if (tid < 128) {
        sk[tid] = bf16f(k[hu * 128 + tid]);
      }
      __syncthreads();
      if (wave < 4) {
        const float kv = sk[tid];
        float ss = wave_sum(kv * kv);
        if (lane == 0) red[wave][0] = ss;
      }
      __syncthreads();
      if (tid == 0) {
        const float tot = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        sh_norm = rsqrtf(tot + 1e-6f);
      }
      __syncthreads();
      if (tid < 128) {
        sk[tid] *= sh_norm;
      }
      __syncthreads();

      // pred = sum_d sk[d] * S[d, v_col]
      float partial = 0.0f;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        partial += sk[d0 + i] * s[i];
      }
      red[d_stripe][v_col] = partial;
      __syncthreads();

      const float pred = red[0][v_col] + red[1][v_col] + red[2][v_col] + red[3][v_col];
      const float vv = bf16f(v[hu * 64 + v_col]);
      const float b = sigmoid_f32(beta_raw[hu]);
      const float delta = b * (vv - pred);

#pragma unroll
      for (int i = 0; i < 32; ++i) {
        s[i] += delta * sk[d0 + i];
      }
      __syncthreads();
    }

    // 4. Read output out = S^T @ sq.
    float out_part = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      out_part += sq[d0 + i] * s[i];
    }
    red[d_stripe][v_col] = out_part;
    __syncthreads();

    // 5. Mamba2 SiLU gate + per-head RMSNorm (v=64, eps=1e-5) * o_norm.
    if (d_stripe == 0) {
      const float y = (red[0][v_col] + red[1][v_col] + red[2][v_col] + red[3][v_col]) * 0.08838834764831845f;
      const float gv = bf16f(gate[((size_t)t * 24 + h) * 64 + v_col]);
      const float gated = y * silu_f32(gv);
      o_buf[v_col] = gated;
      float ss = wave_sum(gated * gated);
      if (lane == 0) red[0][wave] = ss;
    }
    __syncthreads();
    if (d_stripe == 0) {
      const float inv = rsqrtf((red[0][0] + red[0][1]) * (1.0f / 64.0f) + rms_eps);
      const float res = o_buf[v_col] * inv * bf16f(o_norm[h * 64 + v_col]);
      out[((size_t)t * 24 + h) * 64 + v_col] = bf16_rne(res);
    }
    __syncthreads();
  }

  // Write updated state S back to global memory once.
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    sh[(d0 + i) * 64 + v_col] = s[i];
  }
}

// -----------------------------------------------------------------------------
// 4. DSA Sparse MQA Attention (n_heads=16, n_kv_heads=1, head_dim=256, NoPE)
// -----------------------------------------------------------------------------

// Append M rows of k[M, 256], v[M, 256], k_idx[M, 128] into caches at pos0..pos0+M.
// Grid: (M, 1, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_dsa_kv_append_bf16(
    const u16* __restrict__ k, const u16* __restrict__ v, const u16* __restrict__ k_idx,
    u16* __restrict__ k_cache, u16* __restrict__ v_cache, u16* __restrict__ k_idx_cache,
    int pos0, int M) {
  const int t = blockIdx.x;
  if (t >= M) return;
  const int d = threadIdx.x;  // 0..255
  const size_t dst_pos = (size_t)(pos0 + t);
  k_cache[dst_pos * 256 + d] = k[(size_t)t * 256 + d];
  v_cache[dst_pos * 256 + d] = v[(size_t)t * 256 + d];
  if (d < 128) {
    k_idx_cache[dst_pos * 128 + d] = k_idx[(size_t)t * 128 + d];
  }
}

// Lightning indexer scores: scores[t, ik] = sum_{h=0..3} w_idx[t, h] * max(0, dot(q_idx[t,h], k_idx[ik])).
// Causal mask: -1e30f for ik > pos0 + t.
// Grid: (ceil(kv_len / 64), M, 1), Block: 256 (8 waves; each wave handles 8 keys or 1 key/lane?
// Cleaner: 4 keys per block, 64 threads/key -> 2 lanes per 128-dim dot, or 1 wave per key -> 8 keys/block!).
// Grid: (ceil(kv_len / 8), M, 1), Block: 256 (8 waves, 1 key per wave!).
extern "C" __global__ __launch_bounds__(256) void nc_dsa_index_scores_f32(
    const float* __restrict__ q_idx, const u16* __restrict__ k_idx_cache,
    const float* __restrict__ w_idx, float* __restrict__ scores,
    int pos0, int M, int kv_len) {
  const int t = blockIdx.y;
  if (t >= M) return;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ik = blockIdx.x * 8 + wave;
  if (ik >= kv_len) return;

  if (ik > pos0 + t) {
    if (lane == 0) scores[(size_t)t * kv_len + ik] = -1e30f;
    return;
  }

  const u16* kc = k_idx_cache + (size_t)ik * 128;
  const float k0 = bf16f(kc[lane]);
  const float k1 = bf16f(kc[lane + 32]);
  const float k2 = bf16f(kc[lane + 64]);
  const float k3 = bf16f(kc[lane + 96]);

  const float* qt = q_idx + (size_t)t * 4 * 128;
  const float* wt = w_idx + (size_t)t * 4;
  float total = 0.0f;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const float* qh = qt + h * 128;
    float dot = qh[lane] * k0 + qh[lane + 32] * k1 + qh[lane + 64] * k2 + qh[lane + 96] * k3;
    dot = wave_sum(dot);
    total += fmaxf(dot, 0.0f) * wt[h];
  }
  if (lane == 0) {
    scores[(size_t)t * kv_len + ik] = total;
  }
}

// Exact 2-pass 11-bit radix top-K selector (K <= 2048) over scores[t, 0..kv_len].
// Grid: (M, 1, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_dsa_topk_2048(
    const float* __restrict__ scores, int* __restrict__ topk_idx,
    int pos0, int M, int kv_len, int topk) {
  const int t = blockIdx.x;
  if (t >= M) return;
  const int tid = threadIdx.x;
  const int causal_len = min(pos0 + t + 1, kv_len);
  const float* sc = scores + (size_t)t * kv_len;
  int* dst = topk_idx + (size_t)t * topk;

  if (causal_len <= topk) {
    for (int i = tid; i < topk; i += 256) {
      dst[i] = (i < causal_len) ? i : -1;
    }
    return;
  }

  __shared__ u32 hist[2048];
  __shared__ u32 sh_bin1;
  __shared__ u32 sh_bin2;
  __shared__ u32 sh_rem;
  __shared__ u32 sh_out;

  // Pass 1: top 11 bits (bits 31..21)
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int i = tid; i < causal_len; i += 256) {
    const u32 b = float_to_sortable_u32(sc[i]) >> 21;
    atomicAdd(&hist[b], 1u);
  }
  __syncthreads();
  if (tid == 0) {
    u32 acc = 0u;
    u32 chosen = 0u;
    for (int b = 2047; b >= 0; --b) {
      const u32 c = hist[b];
      if (acc + c >= (u32)topk) {
        chosen = (u32)b;
        sh_rem = (u32)topk - acc;
        break;
      }
      acc += c;
    }
    sh_bin1 = chosen;
  }
  __syncthreads();
  const u32 bin1 = sh_bin1;

  // Pass 2: next 11 bits (bits 20..10) within bin1
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int i = tid; i < causal_len; i += 256) {
    const u32 u = float_to_sortable_u32(sc[i]);
    if ((u >> 21) == bin1) {
      const u32 b2 = (u >> 10) & 0x7FFu;
      atomicAdd(&hist[b2], 1u);
    }
  }
  __syncthreads();
  if (tid == 0) {
    u32 acc = 0u;
    u32 chosen = 0u;
    for (int b = 2047; b >= 0; --b) {
      const u32 c = hist[b];
      if (acc + c >= sh_rem) {
        chosen = (u32)b;
        break;
      }
      acc += c;
    }
    sh_bin2 = chosen;
    sh_out = 0u;
  }
  __syncthreads();
  const u32 thresh = (bin1 << 21) | (sh_bin2 << 10);

  // Pass 3a: emit strictly above threshold prefix (top 22 bits > thresh)
  for (int i = tid; i < causal_len; i += 256) {
    const u32 u = float_to_sortable_u32(sc[i]) & 0xFFFFFC00u;
    if (u > thresh) {
      const u32 pos = atomicAdd(&sh_out, 1u);
      if (pos < (u32)topk) dst[pos] = i;
    }
  }
  __syncthreads();

  // Pass 3b: fill remaining slots with entries matching thresh prefix
  for (int i = tid; i < causal_len; i += 256) {
    if (sh_out >= (u32)topk) break;
    const u32 u = float_to_sortable_u32(sc[i]) & 0xFFFFFC00u;
    if (u == thresh) {
      const u32 pos = atomicAdd(&sh_out, 1u);
      if (pos < (u32)topk) dst[pos] = i;
    }
  }
}

// NoPE MQA attention (n_heads=16, n_kv_heads=1, head_dim=256), dense or top-K sparse.
// Grid: (16, M, 1), Block: 256 (1 thread per head_dim element d in 0..255).
extern "C" __global__ __launch_bounds__(256) void nc_dsa_mqa_attn_bf16(
    const u16* __restrict__ q, const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache, const int* __restrict__ topk_idx,
    u16* __restrict__ out, int pos0, int M, int kv_len, int use_sparse, int topk) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (t >= M) return;
  const int d = threadIdx.x;  // 0..255
  const int wave = d >> 5;
  const int lane = d & 31;
  __shared__ float sm[8];
  __shared__ float sh_dot;

  const float q_val = bf16f(q[((size_t)t * 16 + h) * 256 + d]) * 0.0625f;  // 1 / sqrt(256)
  const int causal_len = min(pos0 + t + 1, kv_len);
  const int n_keys = use_sparse ? topk : causal_len;
  const int* idx_row = topk_idx + (size_t)t * topk;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc = 0.0f;

  for (int j = 0; j < n_keys; ++j) {
    const int ik = use_sparse ? idx_row[j] : j;
    if (ik < 0 || ik >= causal_len) continue;

    const float kv = bf16f(k_cache[(size_t)ik * 256 + d]);
    float partial = wave_sum(q_val * kv);
    if (lane == 0) sm[wave] = partial;
    __syncthreads();
    if (wave == 0) {
      float tot = (lane < 8) ? sm[lane] : 0.0f;
      tot = wave_sum(tot);
      if (lane == 0) sh_dot = tot;
    }
    __syncthreads();
    const float score = sh_dot;

    const float m_new = fmaxf(m_max, score);
    const float alpha = expf(m_max - m_new);
    const float p = expf(score - m_new);
    const float vv = bf16f(v_cache[(size_t)ik * 256 + d]);
    acc = acc * alpha + p * vv;
    l_sum = l_sum * alpha + p;
    m_max = m_new;
  }

  const float res = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
  out[((size_t)t * 16 + h) * 256 + d] = bf16_rne(res);
}

// -----------------------------------------------------------------------------
// 5. Latent-Bottleneck MoE Router & Native FITQ t3p5 / t4 Expert Kernels (EP=2)
// -----------------------------------------------------------------------------

// Sigmoid router with score/logit-space bias + exact top-K + NORMALIZED_SIGMOID * routed_scale.
// Grid: (M, 1, 1), Block: 256 (handles num_experts = 512 cleanly).
extern "C" __global__ __launch_bounds__(256) void nc_moe_router_f32(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int* __restrict__ top_ids, float* __restrict__ top_weights,
    int M, int num_experts, int top_k, float routed_scale, int renorm, int bias_on_logits) {
  const int t = blockIdx.x;
  if (t >= M) return;
  const int tid = threadIdx.x;
  __shared__ float probs[512];
  __shared__ float sel[512];
  __shared__ float blk_max[8];
  __shared__ int blk_idx[8];
  __shared__ int chosen_ids[16];
  __shared__ float chosen_probs[16];

  const float* lrow = logits + (size_t)t * num_experts;
  for (int e = tid; e < num_experts; e += 256) {
    const float lg = lrow[e];
    const float p = sigmoid_f32(lg);
    probs[e] = p;
    sel[e] = (bias_on_logits ? lg : p) + biases[e];
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;

  for (int k = 0; k < top_k; ++k) {
    float best_v = -1e30f;
    int best_i = -1;
    for (int e = tid; e < num_experts; e += 256) {
      const float v = sel[e];
      if (v > best_v || (v == best_v && (best_i < 0 || e < best_i))) {
        best_v = v;
        best_i = e;
      }
    }
    // Wave32 argmax
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(best_v, off, 32);
      const int oi = __shfl_xor(best_i, off, 32);
      if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      blk_max[wave] = best_v;
      blk_idx[wave] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
      float gv = -1e30f;
      int gi = -1;
      for (int w = 0; w < 8; ++w) {
        if (blk_max[w] > gv || (blk_max[w] == gv && blk_idx[w] >= 0 && (gi < 0 || blk_idx[w] < gi))) {
          gv = blk_max[w];
          gi = blk_idx[w];
        }
      }
      chosen_ids[k] = gi;
      chosen_probs[k] = (gi >= 0) ? probs[gi] : 0.0f;
      if (gi >= 0) sel[gi] = -1e30f;
    }
    __syncthreads();
  }

  if (tid == 0) {
    float denom = 0.0f;
    for (int k = 0; k < top_k; ++k) denom += chosen_probs[k];
    const float inv = (renorm && denom > 0.0f) ? (routed_scale / denom) : routed_scale;
    int* id_out = top_ids + (size_t)t * top_k;
    float* w_out = top_weights + (size_t)t * top_k;
    for (int k = 0; k < top_k; ++k) {
      id_out[k] = chosen_ids[k];
      w_out[k] = chosen_probs[k] * inv;
    }
  }
}

// Filter top-K assignments to experts owned by this rank [rank_e0, rank_e1).
// Grid: (1, 1, 1), Block: 1 (tiny: M * 10 <= 2560 iterations -> < 2 us).
extern "C" __global__ __launch_bounds__(64) void nc_moe_filter_local(
    const int* __restrict__ top_ids, const float* __restrict__ top_weights,
    int M, int top_k, int rank_e0, int rank_e1,
    int* __restrict__ act_tok, int* __restrict__ act_exp,
    float* __restrict__ act_w, int* __restrict__ act_cnt) {
  if (threadIdx.x != 0) return;
  int cnt = 0;
  for (int t = 0; t < M; ++t) {
    for (int k = 0; k < top_k; ++k) {
      const int e = top_ids[t * top_k + k];
      if (e >= rank_e0 && e < rank_e1) {
        act_tok[cnt] = t;
        act_exp[cnt] = e - rank_e0;
        act_w[cnt] = top_weights[t * top_k + k];
        ++cnt;
      }
    }
  }
  act_cnt[0] = cnt;
}

// Per-expert descriptor table packed into parallel arrays indexed by local expert e in 0..255:
//   streams_ptrs[e]: u64 device addr of FITQ packed streams
//   srow_ptrs[e]:    u64 device addr of f16 s_row[N]
//   units[e]:        f32 FITQ unit
//   codes[e]:        i32 (3 = t3p5, 4 = t4)
//
// Native FITQ gate_up GEMV for NemoChonk experts: [4096, 768] (t3p5 or t4).
// Grid: (256, max_active, 1), Block: 128 (4 waves; each block computes 16 rows for 1 active pair).
extern "C" __global__ __launch_bounds__(128) void nc_fitq_expert_gate_up_f32(
    const float* __restrict__ x_rot_f32,
    const u64* __restrict__ streams_ptrs, const u64* __restrict__ srow_ptrs,
    const float* __restrict__ units, const int* __restrict__ codes,
    const int* __restrict__ act_tok, const int* __restrict__ act_exp,
    const int* __restrict__ act_cnt, float* __restrict__ y_rot_f32) {
  const int pair = blockIdx.y;
  if (pair >= act_cnt[0]) return;
  const int ti = blockIdx.x;  // 0..255 (16 rows each -> 4096)
  const int tid = threadIdx.x;
  const int wave = tid >> 5;  // 0..3
  const int lane = tid & 31;  // 0..31
  const int r = lane >> 1;    // 0..15 (row within 16x16 tile)
  const int half = lane & 1;  // 0 -> cols 0..7, 1 -> cols 8..15

  __shared__ float sx[768];
  __shared__ float wacc[4][16];

  const int tok = act_tok[pair];
  const float* xrow = x_rot_f32 + (size_t)tok * 768;
  for (int i = tid; i < 768; i += 128) sx[i] = xrow[i];
  __syncthreads();

  const int e = act_exp[pair];
  const u32* streams = (const u32*)(uintptr_t)streams_ptrs[e];
  const _Float16* s_row = (const _Float16*)(uintptr_t)srow_ptrs[e];
  const float unit = units[e];
  const int code = codes[e];
  const int tile_words = (code == 3) ? 28 : 32;
  const float centre = (code == 3) ? 21.0f : 28.5f;

  const int t0 = 4 * r + 2 * half;
  const int t1 = t0 + 1;

  float acc = 0.0f;
  // 48 K-tiles of 16 cover K=768.
  for (int tj = wave; tj < 48; tj += 4) {
    const u32* tw = streams + (size_t)(ti * 48 + tj) * tile_words;
    const u32 q0 = (code == 3) ? decode_t3p5_step(tw, t0) : decode_t4_step(tw, t0);
    const u32 q1 = (code == 3) ? decode_t3p5_step(tw, t1) : decode_t4_step(tw, t1);
    const int c0 = tj * 16 + half * 8;
    acc += ((float)(q0 & 0xFFu) - centre) * sx[c0 + 0];
    acc += ((float)((q0 >> 8) & 0xFFu) - centre) * sx[c0 + 1];
    acc += ((float)((q0 >> 16) & 0xFFu) - centre) * sx[c0 + 2];
    acc += ((float)((q0 >> 24) & 0xFFu) - centre) * sx[c0 + 3];
    acc += ((float)(q1 & 0xFFu) - centre) * sx[c0 + 4];
    acc += ((float)((q1 >> 8) & 0xFFu) - centre) * sx[c0 + 5];
    acc += ((float)((q1 >> 16) & 0xFFu) - centre) * sx[c0 + 6];
    acc += ((float)((q1 >> 24) & 0xFFu) - centre) * sx[c0 + 7];
  }

  // Combine half=0 and half=1 for row r.
  acc += __shfl_xor(acc, 1, 32);
  if (half == 0) wacc[wave][r] = acc;
  __syncthreads();

  if (tid < 16) {
    const float sum = wacc[0][tid] + wacc[1][tid] + wacc[2][tid] + wacc[3][tid];
    const int gr = ti * 16 + tid;
    y_rot_f32[(size_t)pair * 4096 + gr] = (sum * unit) * (float)s_row[gr];
  }
}

// Fused MoE mid-stage per active pair:
//   1. Inverse H_128 + gate_up.out_signs on 8 blocks of 128 inside each 1024-wide chunk
//   2. act = sqrelu_clamp_f32(val, clamp_limit)
//   3. Multiply by down.in_signs + forward H_1024 on the 1024-wide chunk -> mid_rot_f32[pair, 4096]
// Grid: (4, max_active, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_moe_mid_had_act_had_f32(
    const float* __restrict__ y_rot_f32,
    const u64* __restrict__ gu_out_signs_ptrs, const u64* __restrict__ dn_in_signs_ptrs,
    const int* __restrict__ act_exp, const int* __restrict__ act_cnt,
    float* __restrict__ mid_rot_f32, float clamp_limit) {
  const int pair = blockIdx.y;
  if (pair >= act_cnt[0]) return;
  const int chunk = blockIdx.x;  // 0..3 -> 1024 elements each
  const int base = chunk * 1024;
  const int tid = threadIdx.x;

  __shared__ float sm[1024];
  const float* src = y_rot_f32 + (size_t)pair * 4096 + base;
  for (int i = tid; i < 1024; i += 256) sm[i] = src[i];
  __syncthreads();

  // Stage A: 8 independent H_128 transforms inside sm[0..1023] (h = 1, 2, 4, 8, 16, 32, 64).
  for (int h = 1; h < 128; h <<= 1) {
    for (int pair_i = tid; pair_i < 512; pair_i += 256) {
      const int bi = (pair_i / h) * (h << 1);
      const int j = pair_i % h;
      const float a = sm[bi + j];
      const float b = sm[bi + j + h];
      sm[bi + j] = a + b;
      sm[bi + j + h] = a - b;
    }
    __syncthreads();
  }

  const int e = act_exp[pair];
  const u8* gu_out_sg = (const u8*)(uintptr_t)gu_out_signs_ptrs[e];
  const u8* dn_in_sg = (const u8*)(uintptr_t)dn_in_signs_ptrs[e];
  const float inv128 = 0.08838834764831845f;

  // Stage B: scale + gu_out_signs + sqrelu_clamp + dn_in_signs.
  for (int i = tid; i < 1024; i += 256) {
    const float v = sm[i] * inv128 * sign_bit(gu_out_sg, base + i);
    const float a = sqrelu_clamp_f32(v, clamp_limit);
    sm[i] = a * sign_bit(dn_in_sg, base + i);
  }
  __syncthreads();

  // Stage C: forward H_1024 across sm[0..1023].
  fwht_smem(sm, 1024, tid, 256);
  const float inv1024 = 0.03125f;
  float* dst = mid_rot_f32 + (size_t)pair * 4096 + base;
  for (int i = tid; i < 1024; i += 256) {
    dst[i] = sm[i] * inv1024;
  }
}

// Native FITQ down GEMV for NemoChonk experts: [768, 4096] (t4 or t3p5).
// Grid: (48, max_active, 1), Block: 256 (8 waves; each block computes 16 rows for 1 active pair).
extern "C" __global__ __launch_bounds__(256) void nc_fitq_expert_down_f32(
    const float* __restrict__ mid_rot_f32,
    const u64* __restrict__ streams_ptrs, const u64* __restrict__ srow_ptrs,
    const float* __restrict__ units, const int* __restrict__ codes,
    const int* __restrict__ act_exp, const int* __restrict__ act_cnt,
    float* __restrict__ dn_rot_f32) {
  const int pair = blockIdx.y;
  if (pair >= act_cnt[0]) return;
  const int ti = blockIdx.x;  // 0..47 (16 rows each -> 768)
  const int tid = threadIdx.x;
  const int wave = tid >> 5;  // 0..7
  const int lane = tid & 31;  // 0..31
  const int r = lane >> 1;    // 0..15
  const int half = lane & 1;  // 0..1

  __shared__ float wacc[8][16];

  const int e = act_exp[pair];
  const u32* streams = (const u32*)(uintptr_t)streams_ptrs[e];
  const _Float16* s_row = (const _Float16*)(uintptr_t)srow_ptrs[e];
  const float unit = units[e];
  const int code = codes[e];
  const int tile_words = (code == 3) ? 28 : 32;
  const float centre = (code == 3) ? 21.0f : 28.5f;

  const float* mrow = mid_rot_f32 + (size_t)pair * 4096;
  const int t0 = 4 * r + 2 * half;
  const int t1 = t0 + 1;

  float acc = 0.0f;
  // 256 K-tiles of 16 cover K=4096.
  for (int tj = wave; tj < 256; tj += 8) {
    const u32* tw = streams + (size_t)(ti * 256 + tj) * tile_words;
    const u32 q0 = (code == 3) ? decode_t3p5_step(tw, t0) : decode_t4_step(tw, t0);
    const u32 q1 = (code == 3) ? decode_t3p5_step(tw, t1) : decode_t4_step(tw, t1);
    const float* xp = mrow + tj * 16 + half * 8;
    acc += ((float)(q0 & 0xFFu) - centre) * xp[0];
    acc += ((float)((q0 >> 8) & 0xFFu) - centre) * xp[1];
    acc += ((float)((q0 >> 16) & 0xFFu) - centre) * xp[2];
    acc += ((float)((q0 >> 24) & 0xFFu) - centre) * xp[3];
    acc += ((float)(q1 & 0xFFu) - centre) * xp[4];
    acc += ((float)((q1 >> 8) & 0xFFu) - centre) * xp[5];
    acc += ((float)((q1 >> 16) & 0xFFu) - centre) * xp[6];
    acc += ((float)((q1 >> 24) & 0xFFu) - centre) * xp[7];
  }

  acc += __shfl_xor(acc, 1, 32);
  if (half == 0) wacc[wave][r] = acc;
  __syncthreads();

  if (tid < 16) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += wacc[w][tid];
    const int gr = ti * 16 + tid;
    dn_rot_f32[(size_t)pair * 768 + gr] = (sum * unit) * (float)s_row[gr];
  }
}

// Inverse H_128 + dn_out_signs + weighted atomicAdd into latent_sum_f32[M, 768].
// Grid: (6, max_active, 1), Block: 128.
extern "C" __global__ __launch_bounds__(128) void nc_moe_down_had_accum_f32(
    const float* __restrict__ dn_rot_f32, const u64* __restrict__ dn_out_signs_ptrs,
    const int* __restrict__ act_tok, const int* __restrict__ act_exp,
    const float* __restrict__ act_w, const int* __restrict__ act_cnt,
    float* __restrict__ latent_sum_f32) {
  const int pair = blockIdx.y;
  if (pair >= act_cnt[0]) return;
  const int blk = blockIdx.x;  // 0..5 (6 x 128 = 768)
  const int base = blk * 128;
  const int tid = threadIdx.x;

  __shared__ float sm[128];
  sm[tid] = dn_rot_f32[(size_t)pair * 768 + base + tid];
  __syncthreads();
  fwht_smem(sm, 128, tid, 128);

  const int e = act_exp[pair];
  const u8* out_sg = (const u8*)(uintptr_t)dn_out_signs_ptrs[e];
  const float inv128 = 0.08838834764831845f;
  const float v = sm[tid] * inv128 * sign_bit(out_sg, base + tid) * act_w[pair];
  const int tok = act_tok[pair];
  atomicAdd(&latent_sum_f32[(size_t)tok * 768 + base + tid], v);
}
