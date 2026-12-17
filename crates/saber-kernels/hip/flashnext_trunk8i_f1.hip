// I8-TRUNK-B4: family 1's GDN-half producer twin for the rotated int8 trunk (`--fn-trunk w8i-hc8-head`), in
// its OWN object: beside `flashnext_trunk8i`'s bodies it moved their code generation, so they keep their bytes.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "i8r_rot.h"

// I8-TRUNK-B4: family 1 (GDN half) for the rotated int8 out_proj, `fn_gdn_norm_r8_sig_t256` (grid [M], 256
// threads, N == 2,048): flashnext_hc.hip's `fn_gdn_norm_q8_sig_body` norm, line for line (its contraction
// pragma; thread t's eight elements t * 8 + e), the bf16 output still stored; then those eight stored bf16
// values x signs -> i8r::rot_vals_t256 (`fn_i8r_rot_q8_g2048`'s law) -> the row's int8 codes + 1 x 128 scales.
union I8Arnq { uint4 u4; __bf16 h[8]; };
extern "C" __global__ __launch_bounds__(256) void fn_gdn_norm_r8_sig_t256(
    const __bf16 *__restrict__ x, const __bf16 *__restrict__ z, long zs,
    const __bf16 *__restrict__ w, __bf16 *__restrict__ out, signed char *__restrict__ q,
    float *__restrict__ scales, int N, float eps, const float *__restrict__ sg) {
#pragma clang fp contract(fast)
  __shared__ float lds[2048];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  x += (long)row * N; z += (long)row * zs; out += (long)row * N;
  q += (long)row * N; scales += (long)row * (N >> 7);
  const int g = tid;
  float sv[8];
  I8Arnq vx, vz, vw;
  vx.u4 = ((const uint4 *)x)[g];
#pragma unroll
  for (int j = 0; j < 8; ++j) sv[j] = (float)vx.h[j];
  float ssq = sv[1] * sv[1];
  ssq = __builtin_fmaf(sv[0], sv[0], ssq);
#pragma unroll
  for (int j = 2; j < 8; ++j) ssq = __builtin_fmaf(sv[j], sv[j], ssq);
  for (int o = 8; o; o >>= 1) ssq += __shfl_xor(ssq, o, 16);
  const float inv = rsqrtf(ssq * (1.f / 128.f) + eps);
  vz.u4 = ((const uint4 *)z)[g];
  vw.u4 = ((const uint4 *)w)[g & 15];
  I8Arnq o;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float zz = (float)vz.h[j];
    const float sgm = 1.f / (1.f + expf(-zz));
    o.h[j] = (__bf16)(((sv[j] * inv) * (float)vw.h[j]) * sgm);
  }
  ((uint4 *)out)[g] = o.u4;
  float v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = (float)o.h[j] * sg[g * 8 + j];
  i8r::rot_vals_t256(v, q, scales, lds);
}
