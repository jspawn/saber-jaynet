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

// Exact FITQ 1.0 + FITQ 2.0 trellis decode constants (FORMAT.md 1.0 §6, 2.0 §2, bit-identical to fitq.rs).
__device__ __forceinline__ u32 sy_k(int ph) {
  return ph == 0 ? 0x229C08B7u : ph == 1 ? 0x1721C301u : ph == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}
__device__ __forceinline__ u32 sp_k0(int ph) {
  return ph == 0 ? 0xA4B0A0D3u : ph == 1 ? 0x56A38BFBu : ph == 2 ? 0x67BC822Du : 0xED744423u;
}
__device__ __forceinline__ u32 sp_k1(int ph) {
  return ph == 0 ? 0xCA260199u : ph == 1 ? 0xE0A3BAE7u : ph == 2 ? 0x30541CA5u : 0x6764AA37u;
}

__device__ __forceinline__ int fitq_tile_words(int code) {
  switch (code) {
    case 0: return 16;   // t2
    case 1: return 20;   // t2p5
    case 2: return 24;   // t3
    case 3: return 28;   // t3p5
    case 4: return 32;   // t4
    case 5: return 40;   // t5
    case 6: return 48;   // t6
    case 10: return 4;   // fq0p5
    case 11: return 6;   // fq0p75
    case 12: return 8;   // fq1
    case 13: return 10;  // fq1p25
    case 14: return 12;  // fq1p5
    case 15: return 14;  // fq1p75
    case 16: return 16;  // fq2
    case 17: return 20;  // fq2p5
    case 18: return 24;  // fq3
    case 19: return 28;  // fq3p5
    case 20: return 32;  // fq4
    case 21: return 36;  // fq4p5
    case 22: return 40;  // fq5
    case 23: return 44;  // fq5p5
    case 24: return 48;  // fq6
    default: return 32;
  }
}

__device__ __forceinline__ float fitq_centre(int code) {
  switch (code) {
    case 0:
    case 1:
    case 2: return 32347.0f / 256.0f;
    case 3:
    case 19: return 21.0f;
    case 4:
    case 20:
    case 21: return 28.5f;
    case 5:
    case 22: return 114.5f;
    case 6: return 112.5f;
    case 10: return 1.5f;
    case 11: return 1.0f;
    case 12: return 7.5f;
    case 13:
    case 14:
    case 15: return 15.0f;
    case 16:
    case 17: return 22.5f;
    case 18: return 19.0f;
    case 23: return 97.5f;
    case 24: return 120.0f;
    default: return 28.5f;
  }
}

// Fast-path decoders for the most common 4.0 / 3.5 bpw codes.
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

__device__ __forceinline__ u32 decode_t3p5_step(const u32* __restrict__ words, int t) {
  const int start = ((t + 1) * 6 + 384 - 24) % 384;
  const int wi = start >> 5;
  const int bi = start & 31;
  const u64 hi = (u64)words[wi];
  const u64 lo = (u64)words[(wi + 1 == 12) ? 0 : (wi + 1)];
  const u32 x = (u32)(((hi << 32) | lo) >> (40 - bi)) & 0x00FFFFFFu;
  const int ph = t & 3;
  const u32 a = x * sp_k0(ph);
  const u32 cc = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
  const u32 f = (words[12 + (t >> 2)] >> (2 * ph)) & 0x03030303u;
  return cc + (f << 2);
}

__device__ __forceinline__ u32 decode_fq2p5_step(const u32* __restrict__ words, int t) {
  int start = (t + 1) * 10 - 32;
  if (start < 0) start += 640;
  const int wi = start >> 5;
  const int bi = start & 31;
  const u64 comb = ((u64)words[wi] << 32) | (u64)words[(wi + 1 == 20) ? 0 : (wi + 1)];
  const u32 x = (u32)(comb >> (32 - bi));
  const int ph = t & 3;
  const u32 m = 0x0F0F0F0Fu;
  const u32 a = x * sp_k0(ph);
  const u32 b = x * sp_k1(ph);
  return (a & m) + ((a >> 4) & m) + (b & m);
}

__device__ __forceinline__ u32 decode_fq3_step(const u32* __restrict__ words, int t) {
  int start = (t + 1) * 8 - 32;
  if (start < 0) start += 512;
  const int wi = start >> 5;
  const int bi = start & 31;
  const u64 comb = ((u64)words[wi] << 32) | (u64)words[(wi + 1) & 15];
  const u32 x = (u32)(comb >> (32 - bi));
  const u32 m = 0x0F0F0F0Fu;
  const u32 a = x * sp_k0(t & 3);
  const u32 cc = (a & m) + ((a >> 4) & m);
  const u32 f = (words[16 + (t >> 3)] >> (t & 7)) & 0x01010101u;
  return cc + (f << 3);
}

__device__ __forceinline__ u32 decode_fq4p5_step(const u32* __restrict__ words, int t) {
  int start = (t + 1) * 10 - 32;
  if (start < 0) start += 640;
  const int wi = start >> 5;
  const int bi = start & 31;
  const u64 comb = ((u64)words[wi] << 32) | (u64)words[(wi + 1 == 20) ? 0 : (wi + 1)];
  const u32 x = (u32)(comb >> (32 - bi));
  const int ph = t & 3;
  const u32 m = 0x0F0F0F0Fu;
  const u32 a = x * sp_k0(ph);
  const u32 b = x * sp_k1(ph);
  const u32 cc = (a & m) + ((a >> 4) & m) + (b & m);
  const u32 f = (words[20 + (t >> 2)] >> (2 * ph)) & 0x03030303u;
  return cc + (f << 2);
}

__device__ __forceinline__ u32 decode_fq5_step(const u32* __restrict__ words, int t) {
  int start = (t + 1) * 8 - 32;
  if (start < 0) start += 512;
  const int wi = start >> 5;
  const int bi = start & 31;
  const u64 comb = ((u64)words[wi] << 32) | (u64)words[(wi + 1) & 15];
  const u32 x = (u32)(comb >> (32 - bi));
  const int ph = t & 3;
  const u32 m = 0x0F0F0F0Fu;
  const u32 a = x * sp_k0(ph);
  const u32 b = x * sp_k1(ph);
  const u32 cc = (a & m) + ((a >> 4) & m) + (b & m);
  const u32* wf = words + 16;
  const int g = t >> 3;
  const int s3 = t & 7;
  u32 f;
  if (s3 == 0) f = wf[3 * g] & 0x07070707u;
  else if (s3 == 1) f = (wf[3 * g] >> 3) & 0x07070707u;
  else if (s3 == 2) f = wf[3 * g + 1] & 0x07070707u;
  else if (s3 == 3) f = (wf[3 * g + 1] >> 3) & 0x07070707u;
  else if (s3 == 4) f = wf[3 * g + 2] & 0x07070707u;
  else if (s3 == 5) f = (wf[3 * g + 2] >> 3) & 0x07070707u;
  else if (s3 == 6) f = ((wf[3 * g] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
  else f = ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
  return (cc << 2) + 7u * f;
}

__device__ __forceinline__ u32 decode_fq6_step(const u32* __restrict__ words, int t) {
  int start = (t + 1) * 8 - 32;
  if (start < 0) start += 512;
  const int wi = start >> 5;
  const int bi = start & 31;
  const u64 comb = ((u64)words[wi] << 32) | (u64)words[(wi + 1) & 15];
  const u32 x = (u32)(comb >> (32 - bi));
  const int ph = t & 3;
  const u32 m = 0x0F0F0F0Fu;
  const u32 a = x * sp_k0(ph);
  const u32 b = x * sp_k1(ph);
  const u32 cc = (a & m) + ((a >> 4) & m) + (b & m) + ((b >> 4) & m);
  const u32 f = (words[16 + (t >> 1)] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  return 3u * cc + (f << 2);
}

// Universal 4-byte decoder for ALL 7 FITQ 1.0 + 15 FITQ 2.0 codes (t in 0..64 -> 4 values).
__device__ __forceinline__ u32 decode_fitq_step(const u32* __restrict__ words, int code, int t) {
  if (code == 4 || code == 20) return decode_t4_step(words, t);
  if (code == 3 || code == 19) return decode_t3p5_step(words, t);
  if (code == 21) return decode_fq4p5_step(words, t);
  if (code == 24) return decode_fq6_step(words, t);
  if (code == 5 || code == 22) return decode_fq5_step(words, t);
  if (code == 18) return decode_fq3_step(words, t);
  if (code == 17) return decode_fq2p5_step(words, t);

  int step = t;
  int qi = 0;
  int ns = 64;
  int ks = 8;
  int L = 32;
  int wc = 16;
  int fam = 2;  // 0=SYAV, 1=Q2, 2=Q3, 3=Q4, 4=V16_LIN, 5=V16_TERN, 6=U4_V8
  int fine = 0;
  u32 sc = 1u;
  u32 delta = 0u;

  switch (code) {
    case 0:  ks = 8;  wc = 16; fam = 0; break;
    case 1:  ks = 10; wc = 20; fam = 0; break;
    case 2:  ks = 12; wc = 24; fam = 0; break;
    case 6:  ks = 8;  wc = 16; fam = 2; fine = 4; sc = 4u; delta = 3u; break;
    case 10: step = t >> 2; qi = t & 3; ns = 16; ks = 8;  wc = 4;  fam = 4; break;
    case 11: step = t >> 2; qi = t & 3; ns = 16; ks = 12; wc = 6;  fam = 5; break;
    case 12: step = t >> 1; qi = t & 1; ns = 32; ks = 8;  wc = 8;  fam = 6; break;
    case 13: step = t >> 1; qi = t & 1; ns = 32; ks = 10; wc = 10; fam = 1; break;
    case 14: step = t >> 1; qi = t & 1; ns = 32; ks = 12; wc = 12; fam = 1; break;
    case 15: ks = 7;  wc = 14; fam = 1; break;
    case 16: ks = 8;  wc = 16; fam = 2; break;
    case 23: ks = 6;  L = 24;  wc = 12; fam = 2; fine = 4; sc = 3u; delta = 4u; break;
    default: break;
  }

  const int b_bits = ns * ks;
  int start = (step + 1) * ks - L;
  if (start < 0) start += b_bits;
  const int wi = start >> 5;
  const int bi = start & 31;
  const u64 comb = ((u64)words[wi] << 32) | (u64)words[(wi + 1 == wc) ? 0 : (wi + 1)];
  const u32 x = (u32)(comb >> (64 - bi - L)) & ((L == 32) ? 0xFFFFFFFFu : 0x00FFFFFFu);
  const int ph = step & 3;

  if (fam == 0) {
    const u32 r1 = x * sy_k(ph);
    return (r1 & 0x87878787u) * 0x11u + r1;
  }

  const u32 m = 0x0F0F0F0Fu;
  const u32 a = x * sp_k0(ph);
  const u32 b = x * sp_k1(ph);
  u32 cc = 0u;
  if (fam == 1) {
    const u32 src = (qi == 0) ? a : b;
    cc = (src & m) + ((src >> 4) & m);
  } else if (fam == 2) {
    cc = (a & m) + ((a >> 4) & m) + (b & m);
  } else if (fam == 3) {
    cc = (a & m) + ((a >> 4) & m) + (b & m) + ((b >> 4) & m);
  } else if (fam == 4) {
    cc = (a >> (2 * qi)) & 0x03030303u;
  } else if (fam == 5) {
    const u32 s = a - ((a >> 1) & 0x55555555u);
    cc = (s >> (2 * qi)) & 0x03030303u;
  } else if (fam == 6) {
    cc = (qi == 0) ? (a & m) : ((a >> 4) & m);
  }

  if (fine == 0) return cc;

  const u32* wf = words + wc;
  u32 f = 0u;
  if (fine == 1) {
    f = (wf[step >> 3] >> (step & 7)) & 0x01010101u;
  } else if (fine == 2) {
    f = (wf[step >> 2] >> (2 * (step & 3))) & 0x03030303u;
  } else if (fine == 4) {
    f = (wf[step >> 1] >> (4 * (step & 1))) & 0x0F0F0F0Fu;
  } else if (fine == 3) {
    const int g = step >> 3;
    const u32 u0 = wf[3 * g];
    const u32 u1 = wf[3 * g + 1];
    const u32 u2 = wf[3 * g + 2];
    const int s3 = step & 7;
    if (s3 == 0) f = u0 & 0x07070707u;
    else if (s3 == 1) f = (u0 >> 3) & 0x07070707u;
    else if (s3 == 2) f = u1 & 0x07070707u;
    else if (s3 == 3) f = (u1 >> 3) & 0x07070707u;
    else if (s3 == 4) f = u2 & 0x07070707u;
    else if (s3 == 5) f = (u2 >> 3) & 0x07070707u;
    else if (s3 == 6) f = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    else f = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
  }
  return sc * cc + delta * f;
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

// Input transform: out_f32 = (rot_in == 1) ? float(x_bf16) : H_{rot_in}(s_in * x_bf16).
// rot_in in {1, 16, 32, 64, 128, 256, 512, 1024}.
// When rot_in == 1: Grid: (ceil(K / 256), M, 1), Block: 256 (in_signs ignored).
// When rot_in > 1:  Grid: (K / rot_in, M, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_had_sign_in_f32(
    const u16* __restrict__ x_bf16, const u8* __restrict__ in_signs,
    float* __restrict__ out_f32, int M, int K, int rot_in) {
  const int blk = blockIdx.x;
  const int t = blockIdx.y;
  if (t >= M) return;
  const int tid = threadIdx.x;
  if (rot_in <= 1) {
    const int c = blk * 256 + tid;
    if (c < K) {
      out_f32[(size_t)t * K + c] = bf16f(x_bf16[(size_t)t * K + c]);
    }
    return;
  }
  __shared__ float sm[1024];
  const int base = blk * rot_in;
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

// Output transform: out_bf16 = act?( (rot_out == 1) ? y_f32 : s_out * H_{rot_out}(y_f32) ).
// rot_out in {1, 16, 32, 64, 128, 256, 512, 1024}.
// If act_clamp > 0.f, applies sqrelu_clamp_f32(val, act_clamp).
// When rot_out == 1: Grid: (ceil(N / 128), M, 1), Block: 128 (out_signs ignored).
// When rot_out > 1:  Grid: (N / rot_out, M, 1), Block: 128.
extern "C" __global__ __launch_bounds__(128) void nc_had_sign_out_bf16(
    const float* __restrict__ y_f32, const u8* __restrict__ out_signs,
    u16* __restrict__ out_bf16, int M, int N, int rot_out, float act_clamp) {
  const int blk = blockIdx.x;
  const int t = blockIdx.y;
  if (t >= M) return;
  const int tid = threadIdx.x;
  if (rot_out <= 1) {
    const int c = blk * 128 + tid;
    if (c < N) {
      float v = y_f32[(size_t)t * N + c];
      if (act_clamp > 0.0f) v = sqrelu_clamp_f32(v, act_clamp);
      out_bf16[(size_t)t * N + c] = bf16_rne(v);
    }
    return;
  }
  __shared__ float sm[1024];
  const int base = blk * rot_out;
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

// Native FITQ plain8 GEMM (FP32 s_row — exact for FITQ 2.0 and lossless for FITQ 1.0):
// y_f32[t, n] = s_row[n] * sum_k x_f32[t, k] * (float(w_u8[n, k]) - 128.0f).
// Grid: (ceil(N / 8), ceil(M / 4), 1), Block: 256 (8 waves, 1 row/wave, TM=4 tokens/block).
// Requires K % 16 == 0.
extern "C" __global__ __launch_bounds__(256) void nc_plain8_gemm_f32(
    const float* __restrict__ x_f32, const u8* __restrict__ w_u8,
    const float* __restrict__ s_row, float* __restrict__ y_f32,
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
    const float sc = s_row[n];
    y_f32[(size_t)t0 * N + n] = acc0 * sc;
    if (tm_cnt > 1) y_f32[(size_t)(t0 + 1) * N + n] = acc1 * sc;
    if (tm_cnt > 2) y_f32[(size_t)(t0 + 2) * N + n] = acc2 * sc;
    if (tm_cnt > 3) y_f32[(size_t)(t0 + 3) * N + n] = acc3 * sc;
  }
}

// Native FITQ 1.0 + 2.0 packed dense GEMM (all 22 codes, row_major or input_major, FP32 s_row):
// Grid: (N / 16, ceil(M / 4), 1), Block: 128 (4 waves, 16 output rows/block, TM=4 tokens/block).
// Requires N % 16 == 0 and K % 16 == 0.
extern "C" __global__ __launch_bounds__(128) void nc_packed_gemm_f32(
    const float* __restrict__ x_f32, const u32* __restrict__ streams,
    const float* __restrict__ s_row, float* __restrict__ y_f32,
    int M, int N, int K, float unit, int code, int input_major) {
  const int ti = blockIdx.x;  // 0 .. N/16 - 1
  const int nt = N >> 4;
  if (ti >= nt) return;
  const int t0 = blockIdx.y * 4;
  const int tm_cnt = min(4, M - t0);
  if (tm_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;  // 0..3
  const int lane = tid & 31;
  const int r = lane >> 1;    // 0..15
  const int half = lane & 1;  // 0..1
  const int kt = K >> 4;
  const int tile_words = fitq_tile_words(code);
  const float centre = fitq_centre(code);

  const int s0 = 4 * r + 2 * half;
  const int s1 = s0 + 1;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int tj = wave; tj < kt; tj += 4) {
    const size_t tile_idx = input_major ? ((size_t)tj * nt + ti) : ((size_t)ti * kt + tj);
    const u32* tw = streams + tile_idx * tile_words;
    const u32 q0 = decode_fitq_step(tw, code, s0);
    const u32 q1 = decode_fitq_step(tw, code, s1);
    const float w0 = (float)(q0 & 0xFFu) - centre;
    const float w1 = (float)((q0 >> 8) & 0xFFu) - centre;
    const float w2 = (float)((q0 >> 16) & 0xFFu) - centre;
    const float w3 = (float)((q0 >> 24) & 0xFFu) - centre;
    const float w4 = (float)(q1 & 0xFFu) - centre;
    const float w5 = (float)((q1 >> 8) & 0xFFu) - centre;
    const float w6 = (float)((q1 >> 16) & 0xFFu) - centre;
    const float w7 = (float)((q1 >> 24) & 0xFFu) - centre;
    const int col = tj * 16 + half * 8;
    const float* x0 = x_f32 + (size_t)t0 * K + col;
    acc0 += w0 * x0[0] + w1 * x0[1] + w2 * x0[2] + w3 * x0[3]
          + w4 * x0[4] + w5 * x0[5] + w6 * x0[6] + w7 * x0[7];
    if (tm_cnt > 1) {
      const float* x1 = x0 + K;
      acc1 += w0 * x1[0] + w1 * x1[1] + w2 * x1[2] + w3 * x1[3]
            + w4 * x1[4] + w5 * x1[5] + w6 * x1[6] + w7 * x1[7];
    }
    if (tm_cnt > 2) {
      const float* x2 = x0 + 2 * K;
      acc2 += w0 * x2[0] + w1 * x2[1] + w2 * x2[2] + w3 * x2[3]
            + w4 * x2[4] + w5 * x2[5] + w6 * x2[6] + w7 * x2[7];
    }
    if (tm_cnt > 3) {
      const float* x3 = x0 + 3 * K;
      acc3 += w0 * x3[0] + w1 * x3[1] + w2 * x3[2] + w3 * x3[3]
            + w4 * x3[4] + w5 * x3[5] + w6 * x3[6] + w7 * x3[7];
    }
  }

  acc0 += __shfl_xor(acc0, 1, 32);
  if (tm_cnt > 1) acc1 += __shfl_xor(acc1, 1, 32);
  if (tm_cnt > 2) acc2 += __shfl_xor(acc2, 1, 32);
  if (tm_cnt > 3) acc3 += __shfl_xor(acc3, 1, 32);

  __shared__ float wacc[4][4][16];
  if (half == 0) {
    wacc[0][wave][r] = acc0;
    if (tm_cnt > 1) wacc[1][wave][r] = acc1;
    if (tm_cnt > 2) wacc[2][wave][r] = acc2;
    if (tm_cnt > 3) wacc[3][wave][r] = acc3;
  }
  __syncthreads();

  if (tid < 16) {
    const int gr = ti * 16 + tid;
    const float sc = unit * s_row[gr];
    const float sum0 = wacc[0][0][tid] + wacc[0][1][tid] + wacc[0][2][tid] + wacc[0][3][tid];
    y_f32[(size_t)t0 * N + gr] = sum0 * sc;
    if (tm_cnt > 1) {
      const float sum1 = wacc[1][0][tid] + wacc[1][1][tid] + wacc[1][2][tid] + wacc[1][3][tid];
      y_f32[(size_t)(t0 + 1) * N + gr] = sum1 * sc;
    }
    if (tm_cnt > 2) {
      const float sum2 = wacc[2][0][tid] + wacc[2][1][tid] + wacc[2][2][tid] + wacc[2][3][tid];
      y_f32[(size_t)(t0 + 2) * N + gr] = sum2 * sc;
    }
    if (tm_cnt > 3) {
      const float sum3 = wacc[3][0][tid] + wacc[3][1][tid] + wacc[3][2][tid] + wacc[3][3][tid];
      y_f32[(size_t)(t0 + 3) * N + gr] = sum3 * sc;
    }
  }
}

// TM=16 variant of nc_plain8_gemm_f32 (reads weights ONCE for up to 16 tokens — 4x less VRAM
// bandwidth on DFlash2 verify & prefill chunks). Grid: (ceil(N / 8), ceil(M / 16), 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_plain8_gemm_m16_f32(
    const float* __restrict__ x_f32, const u8* __restrict__ w_u8,
    const float* __restrict__ s_row, float* __restrict__ y_f32,
    int M, int N, int K) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n = blockIdx.x * 8 + wave;
  if (n >= N) return;
  const int t0 = blockIdx.y * 16;
  const int tm_cnt = min(16, M - t0);
  if (tm_cnt <= 0) return;

  const u8* w_row = w_u8 + (size_t)n * K;
  float acc[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  for (int k = lane * 16; k + 15 < K; k += 512) {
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
    const float* xbase = x_f32 + (size_t)t0 * K + k;
    for (int m = 0; m < tm_cnt; ++m) {
      const float* xm = xbase + (size_t)m * K;
      float s = acc[m];
#pragma unroll
      for (int i = 0; i < 16; ++i) s += xm[i] * wf[i];
      acc[m] = s;
    }
  }

  const float sc = s_row[n];
  for (int m = 0; m < tm_cnt; ++m) {
    const float sum = wave_sum(acc[m]);
    if (lane == 0) y_f32[(size_t)(t0 + m) * N + n] = sum * sc;
  }
}

// TM=16 variant of nc_packed_gemm_f32 (reads packed trellis weights ONCE for up to 16 tokens —
// 4x less VRAM bandwidth on DFlash2 lm_head, trunk verify & prefill).
// Grid: (N / 16, ceil(M / 16), 1), Block: 128.
extern "C" __global__ __launch_bounds__(128) void nc_packed_gemm_m16_f32(
    const float* __restrict__ x_f32, const u32* __restrict__ streams,
    const float* __restrict__ s_row, float* __restrict__ y_f32,
    int M, int N, int K, float unit, int code, int input_major) {
  const int ti = blockIdx.x;
  const int nt = N >> 4;
  if (ti >= nt) return;
  const int t0 = blockIdx.y * 16;
  const int tm_cnt = min(16, M - t0);
  if (tm_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 1;
  const int half = lane & 1;
  const int kt = K >> 4;
  const int tile_words = fitq_tile_words(code);
  const float centre = fitq_centre(code);

  const int s0 = 4 * r + 2 * half;
  const int s1 = s0 + 1;

  float acc[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  for (int tj = wave; tj < kt; tj += 4) {
    const size_t tile_idx = input_major ? ((size_t)tj * nt + ti) : ((size_t)ti * kt + tj);
    const u32* tw = streams + tile_idx * tile_words;
    const u32 q0 = decode_fitq_step(tw, code, s0);
    const u32 q1 = decode_fitq_step(tw, code, s1);
    const float w0 = (float)(q0 & 0xFFu) - centre;
    const float w1 = (float)((q0 >> 8) & 0xFFu) - centre;
    const float w2 = (float)((q0 >> 16) & 0xFFu) - centre;
    const float w3 = (float)((q0 >> 24) & 0xFFu) - centre;
    const float w4 = (float)(q1 & 0xFFu) - centre;
    const float w5 = (float)((q1 >> 8) & 0xFFu) - centre;
    const float w6 = (float)((q1 >> 16) & 0xFFu) - centre;
    const float w7 = (float)((q1 >> 24) & 0xFFu) - centre;
    const int col = tj * 16 + half * 8;
    const float* xbase = x_f32 + (size_t)t0 * K + col;
    for (int m = 0; m < tm_cnt; ++m) {
      const float* xm = xbase + (size_t)m * K;
      acc[m] += w0 * xm[0] + w1 * xm[1] + w2 * xm[2] + w3 * xm[3]
              + w4 * xm[4] + w5 * xm[5] + w6 * xm[6] + w7 * xm[7];
    }
  }

  __shared__ float wacc[16][4][16];
  for (int m = 0; m < tm_cnt; ++m) {
    const float v = acc[m] + __shfl_xor(acc[m], 1, 32);
    if (half == 0) wacc[m][wave][r] = v;
  }
  __syncthreads();

  if (tid < 16) {
    const int gr = ti * 16 + tid;
    const float sc = unit * s_row[gr];
    for (int m = 0; m < tm_cnt; ++m) {
      const float sum = wacc[m][0][tid] + wacc[m][1][tid] + wacc[m][2][tid] + wacc[m][3][tid];
      y_f32[(size_t)(t0 + m) * N + gr] = sum * sc;
    }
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
  }
  __syncthreads();
  const u32 thresh = (bin1 << 21) | (sh_bin2 << 10);

  // Stable compaction on gfx1201 (wave32). Emit higher bins first,
  // then break threshold ties by token position. The order also fixes
  // the reduction order for sparse attention on restored prefixes.
  const int wave = tid >> 5;
  const int lane = tid & 31;
  u32 written = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (int base = 0; base < causal_len && written < (u32)topk; base += 256) {
      const int i = base + tid;
      const u32 u = i < causal_len ? float_to_sortable_u32(sc[i]) & 0xFFFFFC00u : 0;
      const bool keep = i < causal_len && (pass == 0 ? u > thresh : u == thresh);
      const u32 mask = (u32)__ballot(keep);
      if (lane == 0) hist[wave] = __popc(mask);
      __syncthreads();
      u32 pos = written + __popc(mask & ((1u << lane) - 1u));
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w < wave) pos += hist[w];
        written += hist[w];
      }
      if (keep && pos < (u32)topk) dst[pos] = i;
      __syncthreads();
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
//   streams_ptrs[e]: u64 device addr of FITQ packed streams (or plain8 u8 if code == 7)
//   srow_ptrs[e]:    u64 device addr of f32 s_row[N]
//   units[e]:        f32 FITQ unit (1.0 for plain8)
//   codes[e]:        i32 (FitqCode discriminant: 0..6 v1, 10..24 v2, 7 = plain8)
//
// Native FITQ 1.0 + 2.0 gate_up GEMV for NemoChonk experts: [4096, 768] (all codes + input_major).
// Grid: (256, max_active, 1), Block: 128 (4 waves; each block computes 16 rows for 1 active pair).
extern "C" __global__ __launch_bounds__(128) void nc_fitq_expert_gate_up_f32(
    const float* __restrict__ x_rot_f32,
    const u64* __restrict__ streams_ptrs, const u64* __restrict__ srow_ptrs,
    const float* __restrict__ units, const int* __restrict__ codes,
    const int* __restrict__ act_tok, const int* __restrict__ act_exp,
    const int* __restrict__ act_cnt, float* __restrict__ y_rot_f32,
    int input_major) {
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
  const float* s_row = (const float*)(uintptr_t)srow_ptrs[e];
  const float unit = units[e];
  const int code = codes[e];
  const int t0 = 4 * r + 2 * half;
  const int t1 = t0 + 1;

  float acc = 0.0f;
  if (code == 7) {
    // Plain8 row-major u8 [4096, 768].
    const u8* w_row = (const u8*)streams + (size_t)(ti * 16 + r) * 768;
    for (int tj = wave; tj < 48; tj += 4) {
      const int c0 = tj * 16 + half * 8;
      const uint2 w2 = *reinterpret_cast<const uint2*>(w_row + c0);
      acc += ((float)(w2.x & 0xFFu) - 128.0f) * sx[c0 + 0];
      acc += ((float)((w2.x >> 8) & 0xFFu) - 128.0f) * sx[c0 + 1];
      acc += ((float)((w2.x >> 16) & 0xFFu) - 128.0f) * sx[c0 + 2];
      acc += ((float)((w2.x >> 24) & 0xFFu) - 128.0f) * sx[c0 + 3];
      acc += ((float)(w2.y & 0xFFu) - 128.0f) * sx[c0 + 4];
      acc += ((float)((w2.y >> 8) & 0xFFu) - 128.0f) * sx[c0 + 5];
      acc += ((float)((w2.y >> 16) & 0xFFu) - 128.0f) * sx[c0 + 6];
      acc += ((float)((w2.y >> 24) & 0xFFu) - 128.0f) * sx[c0 + 7];
    }
  } else {
    const int tile_words = fitq_tile_words(code);
    const float centre = fitq_centre(code);
    // 48 K-tiles of 16 cover K=768, 256 N-tiles of 16 cover N=4096.
    for (int tj = wave; tj < 48; tj += 4) {
      const size_t tile_idx = input_major ? ((size_t)tj * 256 + ti) : ((size_t)ti * 48 + tj);
      const u32* tw = streams + tile_idx * tile_words;
      const u32 q0 = decode_fitq_step(tw, code, t0);
      const u32 q1 = decode_fitq_step(tw, code, t1);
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
  }

  // Combine half=0 and half=1 for row r.
  acc += __shfl_xor(acc, 1, 32);
  if (half == 0) wacc[wave][r] = acc;
  __syncthreads();

  if (tid < 16) {
    const float sum = wacc[0][tid] + wacc[1][tid] + wacc[2][tid] + wacc[3][tid];
    const int gr = ti * 16 + tid;
    y_rot_f32[(size_t)pair * 4096 + gr] = (sum * unit) * s_row[gr];
  }
}

// Fused MoE mid-stage per active pair (generalized gu_rot_out in {1,128,256,512,1024} and dn_rot_in in {1,128,256,512,1024}):
//   1. If gu_rot_out > 1: inverse H_{gu_rot_out} + gate_up.out_signs inside each 1024-wide chunk
//   2. act = sqrelu_clamp_f32(val, clamp_limit)
//   3. If dn_rot_in > 1: multiply by down.in_signs + forward H_{dn_rot_in} -> mid_rot_f32[pair, 4096]
// Grid: (4, max_active, 1), Block: 256.
extern "C" __global__ __launch_bounds__(256) void nc_moe_mid_had_act_had_f32(
    const float* __restrict__ y_rot_f32,
    const u64* __restrict__ gu_out_signs_ptrs, const u64* __restrict__ dn_in_signs_ptrs,
    const int* __restrict__ act_exp, const int* __restrict__ act_cnt,
    float* __restrict__ mid_rot_f32, float clamp_limit, int gu_rot_out, int dn_rot_in) {
  const int pair = blockIdx.y;
  if (pair >= act_cnt[0]) return;
  const int chunk = blockIdx.x;  // 0..3 -> 1024 elements each
  const int base = chunk * 1024;
  const int tid = threadIdx.x;

  __shared__ float sm[1024];
  const float* src = y_rot_f32 + (size_t)pair * 4096 + base;
  for (int i = tid; i < 1024; i += 256) sm[i] = src[i];
  __syncthreads();

  // Stage A: independent H_{gu_rot_out} transforms inside sm[0..1023].
  if (gu_rot_out > 1) {
    for (int h = 1; h < gu_rot_out; h <<= 1) {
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
  }

  const int e = act_exp[pair];
  const u8* gu_out_sg = (gu_rot_out > 1) ? (const u8*)(uintptr_t)gu_out_signs_ptrs[e] : nullptr;
  const u8* dn_in_sg = (dn_rot_in > 1) ? (const u8*)(uintptr_t)dn_in_signs_ptrs[e] : nullptr;
  const float inv_out = (gu_rot_out > 1) ? rsqrtf((float)gu_rot_out) : 1.0f;

  // Stage B: scale + gu_out_signs + sqrelu_clamp + dn_in_signs.
  for (int i = tid; i < 1024; i += 256) {
    float v = sm[i] * inv_out;
    if (gu_out_sg != nullptr) v *= sign_bit(gu_out_sg, base + i);
    float a = sqrelu_clamp_f32(v, clamp_limit);
    if (dn_in_sg != nullptr) a *= sign_bit(dn_in_sg, base + i);
    sm[i] = a;
  }
  __syncthreads();

  // Stage C: forward H_{dn_rot_in} across sm[0..1023].
  if (dn_rot_in > 1) {
    for (int h = 1; h < dn_rot_in; h <<= 1) {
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
  }
  const float inv_in = (dn_rot_in > 1) ? rsqrtf((float)dn_rot_in) : 1.0f;
  float* dst = mid_rot_f32 + (size_t)pair * 4096 + base;
  for (int i = tid; i < 1024; i += 256) {
    dst[i] = sm[i] * inv_in;
  }
}

// Native FITQ 1.0 + 2.0 down GEMV for NemoChonk experts: [768, 4096] (all codes + input_major).
// Grid: (48, max_active, 1), Block: 256 (8 waves; each block computes 16 rows for 1 active pair).
extern "C" __global__ __launch_bounds__(256) void nc_fitq_expert_down_f32(
    const float* __restrict__ mid_rot_f32,
    const u64* __restrict__ streams_ptrs, const u64* __restrict__ srow_ptrs,
    const float* __restrict__ units, const int* __restrict__ codes,
    const int* __restrict__ act_exp, const int* __restrict__ act_cnt,
    float* __restrict__ dn_rot_f32, int input_major) {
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
  const float* s_row = (const float*)(uintptr_t)srow_ptrs[e];
  const float unit = units[e];
  const int code = codes[e];
  const float* mrow = mid_rot_f32 + (size_t)pair * 4096;
  const int t0 = 4 * r + 2 * half;
  const int t1 = t0 + 1;

  float acc = 0.0f;
  if (code == 7) {
    // Plain8 row-major u8 [768, 4096].
    const u8* w_row = (const u8*)streams + (size_t)(ti * 16 + r) * 4096;
    for (int tj = wave; tj < 256; tj += 8) {
      const int c0 = tj * 16 + half * 8;
      const uint2 w2 = *reinterpret_cast<const uint2*>(w_row + c0);
      const float* xp = mrow + c0;
      acc += ((float)(w2.x & 0xFFu) - 128.0f) * xp[0];
      acc += ((float)((w2.x >> 8) & 0xFFu) - 128.0f) * xp[1];
      acc += ((float)((w2.x >> 16) & 0xFFu) - 128.0f) * xp[2];
      acc += ((float)((w2.x >> 24) & 0xFFu) - 128.0f) * xp[3];
      acc += ((float)(w2.y & 0xFFu) - 128.0f) * xp[4];
      acc += ((float)((w2.y >> 8) & 0xFFu) - 128.0f) * xp[5];
      acc += ((float)((w2.y >> 16) & 0xFFu) - 128.0f) * xp[6];
      acc += ((float)((w2.y >> 24) & 0xFFu) - 128.0f) * xp[7];
    }
  } else {
    const int tile_words = fitq_tile_words(code);
    const float centre = fitq_centre(code);
    // 256 K-tiles of 16 cover K=4096, 48 N-tiles of 16 cover N=768.
    for (int tj = wave; tj < 256; tj += 8) {
      const size_t tile_idx = input_major ? ((size_t)tj * 48 + ti) : ((size_t)ti * 256 + tj);
      const u32* tw = streams + tile_idx * tile_words;
      const u32 q0 = decode_fitq_step(tw, code, t0);
      const u32 q1 = decode_fitq_step(tw, code, t1);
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
  }

  acc += __shfl_xor(acc, 1, 32);
  if (half == 0) wacc[wave][r] = acc;
  __syncthreads();

  if (tid < 16) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += wacc[w][tid];
    const int gr = ti * 16 + tid;
    dn_rot_f32[(size_t)pair * 768 + gr] = (sum * unit) * s_row[gr];
  }
}

// Inverse H_{dn_rot_out} + dn_out_signs + ordered weighted sum into latent_sum_f32[M, 768].
// Supports dn_rot_out in {1, 128, 256}.
// Grid: (768 / max(dn_rot_out, 128), max_active, 1), Block: 128.
extern "C" __global__ __launch_bounds__(128) void nc_moe_down_had_accum_f32(
    const float* __restrict__ dn_rot_f32, const u64* __restrict__ dn_out_signs_ptrs,
    const int* __restrict__ act_tok, const int* __restrict__ act_exp,
    const float* __restrict__ act_w, const int* __restrict__ act_cnt,
    float* __restrict__ latent_sum_f32, int dn_rot_out) {
  // nc_moe_filter_local emits contiguous runs in router order. One CTA
  // owns each (token, tile), avoiding scheduling-dependent floating point
  // atomics. Tokens without local experts retain the caller's zero fill.
  const int first = blockIdx.y;
  if (first >= act_cnt[0]) return;
  const int tok = act_tok[first];
  if (first && act_tok[first - 1] == tok) return;
  const int tid = threadIdx.x;
  const int base = blockIdx.x * max(dn_rot_out, 128);
  float lo = 0.0f, hi = 0.0f;
  __shared__ float sm[256];
  for (int pair = first; pair < act_cnt[0] && act_tok[pair] == tok; ++pair) {
    const float w = act_w[pair];
    const float* row = dn_rot_f32 + (size_t)pair * 768 + base;
    if (dn_rot_out <= 1) {
      lo += row[tid] * w;
      continue;
    }
    for (int i = tid; i < dn_rot_out; i += 128) sm[i] = row[i];
    __syncthreads();
    fwht_smem(sm, dn_rot_out, tid, 128);
    const u8* signs = (const u8*)(uintptr_t)dn_out_signs_ptrs[act_exp[pair]];
    const float inv = rsqrtf((float)dn_rot_out);
    lo += sm[tid] * inv * sign_bit(signs, base + tid) * w;
    if (dn_rot_out == 256)
      hi += sm[tid + 128] * inv * sign_bit(signs, base + tid + 128) * w;
    __syncthreads();
  }
  float* dst = latent_sum_f32 + (size_t)tok * 768 + base;
  dst[tid] = lo;
  if (dn_rot_out == 256) dst[tid + 128] = hi;
}

// -----------------------------------------------------------------------------
// 6. DFlash2 helper: fast exact top-K (K <= 32) over F32 logits [rows, width]
// -----------------------------------------------------------------------------

__device__ __forceinline__ bool nc_top_better(float av, int ai, float bv, int bi) {
  return av > bv || (av == bv && ai < bi);
}

// Grid: (rows, 1, 1), Block: 256 (8 waves cooperatively find exact top-K with lowest-id tie-break).
// Two-pass threshold filter: pass 1 finds per-thread maxima (256 values -> exact lower bound thr
// on the global K-th value), pass 2 gathers all elements >= thr into shared memory (~32..64 items)
// and extracts exact top-K in LDS. Falls back to exact multi-pass scan only if >1024 elements tie >= thr.
extern "C" __global__ __launch_bounds__(256) void nc_top32_f32(
    const float* __restrict__ logits, float* __restrict__ values,
    long* __restrict__ indices, int rows, int width, int k) {
  const int row = blockIdx.x;
  if (row >= rows || k <= 0 || k > 32) return;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm_tmax[256];
  __shared__ float cand_v[1024];
  __shared__ int cand_i[1024];
  __shared__ int cand_cnt;
  __shared__ float sh_thr;
  __shared__ float wv[8];
  __shared__ int wi[8];
  __shared__ float sh_prev_v;
  __shared__ int sh_prev_i;

  const float* lrow = logits + (size_t)row * width;

  // Pass 1: per-thread max over coalesced float4 loads.
  float tmax = -INFINITY;
  const int w4 = width >> 2;
  const float4* lrow4 = reinterpret_cast<const float4*>(lrow);
  for (int i = tid; i < w4; i += 256) {
    const float4 f = lrow4[i];
    tmax = fmaxf(tmax, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w)));
  }
  for (int i = (w4 << 2) + tid; i < width; i += 256) {
    tmax = fmaxf(tmax, lrow[i]);
  }
  sm_tmax[tid] = tmax;
  if (tid == 0) cand_cnt = 0;
  __syncthreads();

  // Thread 0 finds the K-th largest of the 256 thread maxima (exact lower bound on global top-K).
  if (tid == 0) {
    float topk[32];
    for (int j = 0; j < k; ++j) topk[j] = -INFINITY;
    for (int t = 0; t < 256; ++t) {
      const float v = sm_tmax[t];
      if (v > topk[k - 1]) {
        int p = k - 1;
        while (p > 0 && v > topk[p - 1]) {
          topk[p] = topk[p - 1];
          --p;
        }
        topk[p] = v;
      }
    }
    sh_thr = topk[k - 1];
  }
  __syncthreads();
  const float thr = sh_thr;

  // Pass 2: gather all (v, idx) with v >= thr into shared memory.
  for (int i = tid; i < w4; i += 256) {
    const float4 f = lrow4[i];
    const int base = i << 2;
    if (f.x >= thr) { const int p = atomicAdd(&cand_cnt, 1); if (p < 1024) { cand_v[p] = f.x; cand_i[p] = base + 0; } }
    if (f.y >= thr) { const int p = atomicAdd(&cand_cnt, 1); if (p < 1024) { cand_v[p] = f.y; cand_i[p] = base + 1; } }
    if (f.z >= thr) { const int p = atomicAdd(&cand_cnt, 1); if (p < 1024) { cand_v[p] = f.z; cand_i[p] = base + 2; } }
    if (f.w >= thr) { const int p = atomicAdd(&cand_cnt, 1); if (p < 1024) { cand_v[p] = f.w; cand_i[p] = base + 3; } }
  }
  for (int i = (w4 << 2) + tid; i < width; i += 256) {
    const float v = lrow[i];
    if (v >= thr) { const int p = atomicAdd(&cand_cnt, 1); if (p < 1024) { cand_v[p] = v; cand_i[p] = i; } }
  }
  __syncthreads();

  const int n_cand = cand_cnt;
  if (n_cand >= k && n_cand <= 1024) {
    if (tid == 0) {
      float prev_v = 0.0f;
      int prev_i = -1;
      for (int pass = 0; pass < k; ++pass) {
        float best_v = -INFINITY;
        int best_i = 0x7FFFFFFF;
        for (int c = 0; c < n_cand; ++c) {
          const float v = cand_v[c];
          const int idx = cand_i[c];
          if (pass > 0 && !(v < prev_v || (v == prev_v && idx > prev_i))) continue;
          if (nc_top_better(v, idx, best_v, best_i)) {
            best_v = v;
            best_i = idx;
          }
        }
        values[(size_t)row * k + pass] = best_v;
        indices[(size_t)row * k + pass] = (long)best_i;
        prev_v = best_v;
        prev_i = best_i;
      }
    }
    return;
  }

  // Exact fallback if >1024 elements tied at >= thr.
  if (tid == 0) {
    sh_prev_v = 0.0f;
    sh_prev_i = -1;
  }
  __syncthreads();
  for (int pass = 0; pass < k; ++pass) {
    const float prev_v = sh_prev_v;
    const int prev_i = sh_prev_i;
    float best_v = -INFINITY;
    int best_i = 0x7FFFFFFF;
    for (int i = tid; i < width; i += 256) {
      const float v = lrow[i];
      if (pass > 0 && !(v < prev_v || (v == prev_v && i > prev_i))) continue;
      if (nc_top_better(v, i, best_v, best_i)) {
        best_v = v;
        best_i = i;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(best_v, off, 32);
      const int oi = __shfl_xor(best_i, off, 32);
      if (nc_top_better(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      wv[wave] = best_v;
      wi[wave] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
      float gv = -INFINITY;
      int gi = 0x7FFFFFFF;
      for (int w = 0; w < 8; ++w) {
        if (nc_top_better(wv[w], wi[w], gv, gi)) {
          gv = wv[w];
          gi = wi[w];
        }
      }
      values[(size_t)row * k + pass] = gv;
      indices[(size_t)row * k + pass] = (long)gi;
      sh_prev_v = gv;
      sh_prev_i = gi;
    }
    __syncthreads();
  }
}
