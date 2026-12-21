// Reconstruct one Qwen4 down/up pair into the rank's reusable BF16 buffers.
// Each plain8 record contains [u8 codes, f16 row scales, output signs, input signs].
// Keep the FITQ decoder's column-before-row order and FP32 butterflies.
namespace hc_fitq {
constexpr int size = 8192 * 256;
__device__ __forceinline__ float sign(const unsigned char* bits, int j) {
  return bits[j >> 3] & (1 << (j & 7)) ? -1.f : 1.f;
}

template<int N>
__device__ __forceinline__ void transform(float (&v)[N]) {
#pragma unroll
  for (int h = 1; h < N; h *= 2) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      if (!(i & h)) {
        float a = v[i], b = v[i+h];
        v[i] = a + b;
        v[i+h] = a - b;
      }
    }
  }
}
}

// A wave owns 32 adjacent columns. Exchange the low four row bits via LDS.
extern "C" __global__ __launch_bounds__(256) void qw4_hc_fitq_cols(
    const unsigned char* down, const unsigned char* up, float* tmp) {
  using namespace hc_fitq;
  __shared__ float tile[128][32];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int k = blockIdx.y ? 256 : 8192;
  const auto* rec = blockIdx.y ? up : down;
  const auto* scale = reinterpret_cast<const _Float16*>(rec + size);
  const auto* signs = rec + size + 2 * (size / k);
  const int base = blockIdx.x / (k / 32) * 128;
  const int c = (blockIdx.x % (k / 32)) * 32 + lane;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int r = wave + i * 8;
    tile[r][lane] = (float(rec[(base+r)*k+c])-128.f) * float(scale[base+r]);
  }
  __syncthreads();
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = tile[wave * 16 + i][lane];
  transform(v);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 16; ++i) tile[wave * 16 + i][lane] = v[i];
  __syncthreads();
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = tile[i * 16 + half * 8 + wave][lane];
    transform(w);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = base + i * 16 + half * 8 + wave;
      tmp[blockIdx.y * size + r*k+c] = w[i] * 0.08838834764831845f * sign(signs, r);
    }
  }
}

namespace hc_fitq {
// First transform each contiguous group of 32 columns in a wave, then
// transpose through LDS to finish the remaining butterflies in registers.
template<int K>
__device__ __forceinline__ void rows(const unsigned char* rec, const float* tmp,
                                     unsigned short* out, int r) {
  __shared__ float buf[K];
  const int t = threadIdx.x;
  const auto* signs = rec + size + 2 * (size/K) + (size/K)/8;
#pragma unroll
  for (int j = 0; j < K; j += 256) {
    float x = tmp[r*K + j+t];
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      float y = __shfl_xor(x, d, 32);
      x = t & d ? y - x : x + y;
    }
    buf[j+t] = x;
  }
  __syncthreads();
  constexpr int M = K / 256;
  float v[M];
#pragma unroll
  for (int i = 0; i < M; ++i) v[i] = buf[(t/32*M+i)*32 + (t&31)];
  transform(v);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < M; ++i) buf[(t/32*M+i)*32 + (t&31)] = v[i];
  __syncthreads();
#pragma unroll
  for (int col = t; col < K/8; col += 256) {
    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = buf[j*K/8+col];
    transform(w);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = j*K/8 + col;
      const float x = w[j] * (K == 256 ? 0.0625f : 0.011048543456039806f) * sign(signs,c);
      const unsigned u = __float_as_uint(x);
      out[r*K+c] = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
    }
  }
}
}
extern "C" __global__ __launch_bounds__(256) void qw4_hc_fitq_rows(
    const unsigned char* down, const unsigned char* up, const float* tmp, unsigned short* out) {
  using namespace hc_fitq;
  if (blockIdx.x < 256) rows<8192>(down, tmp, out, blockIdx.x);
  else rows<256>(up, tmp+size, out+size, blockIdx.x-256);
}
