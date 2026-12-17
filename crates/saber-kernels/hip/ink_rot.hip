// Inkling 2 (inkling2_loop) prefill trunk: ROTATED per-row int8 activation codes, INK-ROT (docs/INKLING2.md
// INK-ROT). Saber's own. A NUMERICS arm (`--ink-num i8r,r<B>`), never a default without the user's word.
//
//   ink_rot_q8r_h<B>(x, ldx, sg, qa, sa, K): one workgroup a row, one wave a B-wide block of K (K / B waves,
//       B = 128 | 256, K % B == 0, K / B <= 32): y = (x o sg) H_B / sqrt(B) per block (sg = +-1 a channel, f32;
//       H_B = the Sylvester Hadamard: every index bit's butterfly, lane-local bits in registers, the 5 lane
//       bits by DPP-free __shfl_xor), then ONE scale a row: sa = amax(|y|) / 127, qa = rint(y x 127 / amax)
//       -- ink_num_q8r's law on the rotated row. The weights carry the same transform (W' = (W o sg) H_B /
//       sqrt(B), requantized offline: tools/pack/build_inkrot_overlay.py), so X W^T = X' W'^T exactly in real
//       arithmetic; the GEMM is INK-NUM's `ink_num_i8r_*` unchanged.
//   ink_rot_q8g_h<B>: the same rotation with ONE scale a (row, B-block): sa [M, K / B] (M1's group codes on the
//       rotated block; probe-only: no engine GEMM reads per-block activation scales).
// -ffp-contract=off (saber-kbuild's `ink_` row).
#include <hip/hip_runtime.h>

template <int B>
__device__ __forceinline__ void rot_block(const float* __restrict__ xr, const float* __restrict__ sg, int k0,
                                          int lane, float (&v)[B / 32]) {
#pragma clang fp contract(off)
  constexpr int E = B / 32;
  // lane holds elements k0 + lane * E .. + E - 1 (the low log2(E) index bits in registers)
#pragma unroll
  for (int e = 0; e < E; ++e) v[e] = xr[k0 + lane * E + e] * sg[k0 + lane * E + e];
#pragma unroll
  for (int s = 1; s < E; s <<= 1) {
#pragma unroll
    for (int e = 0; e < E; ++e) {
      if ((e & s) == 0) {
        const float a = v[e], b = v[e + s];
        v[e] = a + b;
        v[e + s] = a - b;
      }
    }
  }
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const bool hi = (lane & o) != 0;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const float p = __shfl_xor(v[e], o, 32);
      v[e] = hi ? p - v[e] : v[e] + p;
    }
  }
  constexpr float nrm = B == 256 ? 0.0625f : 0.08838834764831845f;  // 1 / sqrt(B)
#pragma unroll
  for (int e = 0; e < E; ++e) v[e] = v[e] * nrm;
}

template <int B, bool G>
__device__ __forceinline__ void rot_q8(const float* __restrict__ x, int ldx, const float* __restrict__ sg,
                                       unsigned char* __restrict__ qa, float* __restrict__ sa, int K) {
#pragma clang fp contract(off)
  constexpr int E = B / 32;
  __shared__ float red[32];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int k0 = wave * B;
  const float* xr = x + (long)m * ldx;
  float v[E];
  rot_block<B>(xr, sg, k0, lane, v);
  float am = 0.f;
#pragma unroll
  for (int e = 0; e < E; ++e) am = fmaxf(am, fabsf(v[e]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  if (!G) {
    if (lane == 0) red[wave] = am;
    __syncthreads();
    const int nw = K / B;
    am = red[0];
    for (int i = 1; i < nw; ++i) am = fmaxf(am, red[i]);
  }
  const float inv = am > 0.f ? 127.f / am : 0.f;
  unsigned w[(E + 3) / 4];
#pragma unroll
  for (int i = 0; i < (E + 3) / 4; ++i) w[i] = 0u;
#pragma unroll
  for (int e = 0; e < E; ++e)
    w[e >> 2] |= ((unsigned)(unsigned char)(int)__builtin_rintf(v[e] * inv)) << (8 * (e & 3));
  unsigned char* dst = qa + (long)m * K + k0 + lane * E;
  if constexpr (E == 8) {
    *(uint2*)dst = make_uint2(w[0], w[1]);
  } else {
    *(unsigned*)dst = w[0];
  }
  if (G) {
    if (lane == 0) sa[(long)m * (K / B) + wave] = am / 127.f;
  } else if (tid == 0) {
    sa[m] = am / 127.f;
  }
}

#define ROT_Q8(NAME, B, G)                                                                                   \
  extern "C" __global__ __launch_bounds__(1024) void NAME(const float* __restrict__ x, int ldx,              \
                                                          const float* __restrict__ sg,                      \
                                                          unsigned char* __restrict__ qa,                    \
                                                          float* __restrict__ sa, int K) {                   \
    rot_q8<B, G>(x, ldx, sg, qa, sa, K);                                                                     \
  }
ROT_Q8(ink_rot_q8r_h256, 256, false)
ROT_Q8(ink_rot_q8r_h128, 128, false)
ROT_Q8(ink_rot_q8g_h256, 256, true)
