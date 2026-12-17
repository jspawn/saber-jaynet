// I8-TRUNK-B4: the rotated int8 row of the trunk's out / o input, produced ONCE a row by the producer that
// owns it (families 5 / 7's twins) -- `fn_i8r_rot_q8_g2048`'s body (flashnext_trunk8i.hip) at K = 2,048 for
// one row in a 256-thread block, its text and its stage order: x (bf16) * signs (exact, +-1) -> FWHT-2048
// (k-bits 0..2 in the thread, 3..7 shfl_xor, 8..10 LDS; the lower index a + b, the upper a - b, fp32) ->
// x 2048^-1/2 -> the 1 x 128 group scale amax / 127 (a real division) -> rne codes clamped to +-127.
// Every op rounds on its own (the products x * signs are exact, so contraction cannot change a bit).
//   THE BYTE LAW: == tools/capture/i8tb/i8tb_ref.py rot_fwht + q8g (i8tb_gate.py `b4`).
//
// i8r::row_last: the cross-block form -- every block of a row has stored its part of the bf16 row; each
// arrives on a self-resetting counter (release), the LAST arriver (acquire) rotates the whole row.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace i8r {

// I8-TRUNK-B5: the same butterflies (the same partner value, the same operand order, every op rounded on its
// own), moved: lane exchanges on DPP16 row_xmask / v_permlanex16 (FN49b's `fn_dpp_xor`, the same partner
// lane as `__shfl_xor`, no ds_bpermute round trip; every lane active), and the cross-wave bits in ONE LDS
// exchange (every thread reads the 8 waves' values of its lane and runs bits 8..10 on all of them, keeping
// its own) behind LDS-only barriers (a __syncthreads() is a release fence = s_wait_loadcnt 0 on gfx12).
__device__ __forceinline__ float dxor(float v, int o) {
  const int x = __builtin_bit_cast(int, v);
  int y;
  switch (o) {
    case 16: y = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false); break;
    case 8: y = __builtin_amdgcn_update_dpp(x, x, 0x168, 0xf, 0xf, false); break;
    case 4: y = __builtin_amdgcn_update_dpp(x, x, 0x164, 0xf, 0xf, false); break;
    case 2: y = __builtin_amdgcn_update_dpp(x, x, 0x162, 0xf, 0xf, false); break;
    default: y = __builtin_amdgcn_update_dpp(x, x, 0x161, 0xf, 0xf, false); break;
  }
  return __builtin_bit_cast(float, y);
}
__device__ __forceinline__ void lds_bar() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ void fwht2048_t256(float v[8], float *lds) {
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
      const float o = dxor(v[e], h);
      v[e] = up ? o - v[e] : v[e] + o;
    }
  }
  // bits 8..10 (the wave index): lower' = lower + upper, upper' = lower - upper, as the partner form
  lds_bar();  // a previous call's readers are done with lds
  *(float4 *)(lds + tid * 8) = float4{v[0], v[1], v[2], v[3]};
  *(float4 *)(lds + tid * 8 + 4) = float4{v[4], v[5], v[6], v[7]};
  lds_bar();
#pragma unroll
  for (int e2 = 0; e2 < 2; ++e2) {
    float u[8][4];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float4 t = *(const float4 *)(lds + (lane + w * 32) * 8 + e2 * 4);
      u[w][0] = t.x; u[w][1] = t.y; u[w][2] = t.z; u[w][3] = t.w;
    }
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      const int h = 1 << b;
#pragma unroll
      for (int w = 0; w < 8; ++w)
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
      for (int w = 1; w < 8; ++w) r = wave == w ? u[w][e] : r;
      v[e2 * 4 + e] = r;
    }
  }
}
// thread t's eight values x[t * 8 + e] * signs (already multiplied) -> the row's q int8 [2048], qs f32 [16]
__device__ __forceinline__ void rot_vals_t256(float v[8], signed char *__restrict__ q,
                                              float *__restrict__ qs, float *lds) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int kb = tid * 8;
  fwht2048_t256(v, lds);
#pragma unroll
  for (int e = 0; e < 8; ++e) v[e] *= 0.02209708691207961f;
  float a = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) a = fmaxf(a, fabsf(v[e]));
#pragma unroll
  for (int d = 1; d < 16; d <<= 1) a = fmaxf(a, dxor(a, d));
  const float s = a / 127.f;
  unsigned int w0 = 0, w1 = 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float c = s > 0.f ? rintf(v[e] / s) : 0.f;
    c = fminf(fmaxf(c, -127.f), 127.f);
    const unsigned int b = ((unsigned int)((int)c) & 0xffu) << ((e & 3) * 8);
    if (e < 4) w0 |= b; else w1 |= b;
  }
  typedef unsigned int u32x2_t __attribute__((ext_vector_type(2)));
  *(u32x2_t *)(q + kb) = u32x2_t{w0, w1};
  if ((lane & 15) == 0) qs[kb / 128] = s;
}

// one 2,048 row: x bf16 [2048] -> q int8 [2048], qs f32 [16]; 256 threads, lds 2,048 floats
__device__ __forceinline__ void rot_row_t256(const __bf16 *x, const float *__restrict__ signs,
                                             signed char *__restrict__ q, float *__restrict__ qs,
                                             float *lds) {
  const int kb = threadIdx.x * 8;
  float v[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) v[e] = (float)x[kb + e] * signs[kb + e];
  rot_vals_t256(v, q, qs, lds);
}

// ============================================================ I8-TRUNK-B6: the had_128 block rotation
// A 128 block == one 1 x 128 activation group == 16 lanes x 8 values (a DPP16 row): x * signs -> FWHT-128
// (k-bits 0..2 in the thread, 3..6 = lane bits 0..3 on DPP16 row_xmask; the lower index a + b, the upper
// a - b, fp32) -> x f32(128^-1/2) -> the group scale amax / 127 (a real division) -> rne codes clamped to
// +-127. No LDS, no barrier, no cross-wave or cross-workgroup exchange: the row needs no last arriver.
//   THE BYTE LAW: == i8tb_ref.py rot_fwht(hb=128) + q8g (i8tb_gate.py `b6`).
// The caller's 16-lane group must be a whole DPP16 row (lanes 0..15 or 16..31), all lanes active; v[] holds
// x * signs for the lane's j = (lane & 15) * 8 + e of the block; q gets the lane's 8 codes, qs the scale
// (written by the group's lane 0).
__device__ __forceinline__ void rot8_b128(float v[8], signed char *__restrict__ q, float *__restrict__ qs) {
  const int lane = threadIdx.x & 31;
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
  for (int b = 0; b < 4; ++b) {
    const int h = 1 << b;
    const bool up = lane & h;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float o = dxor(v[e], h);
      v[e] = up ? o - v[e] : v[e] + o;
    }
  }
  float a = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) a = fmaxf(a, fabsf(v[e]));
#pragma unroll
  for (int d = 1; d < 16; d <<= 1) a = fmaxf(a, dxor(a, d));
  const float s = a * 0.0006959712413253421f;  // a * (1 / (127 * sqrt(128)))
  const float inv = a > 0.f ? __fdiv_rn(127.f, a) : 0.f;
  unsigned int w0 = 0, w1 = 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float c = rintf(v[e] * inv);
    c = fminf(fmaxf(c, -127.f), 127.f);
    const unsigned int bb = ((unsigned int)((int)c) & 0xffu) << ((e & 3) * 8);
    if (e < 4) w0 |= bb; else w1 |= bb;
  }
  typedef unsigned int u32x2b_t __attribute__((ext_vector_type(2)));
  *(u32x2b_t *)q = u32x2b_t{w0, w1};
  if ((lane & 15) == 0) *qs = s;
}

// The block's arrival on `ctr` (of `n` arrivals); true in the last arriver's block (the counter reset).
// Every thread's own stores are fenced before the block arrives; the last arriver fences again before
// it reads the other blocks' stores.
__device__ __forceinline__ bool arrive_last(int *ctr, int n, int &s_last) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int old = atomicAdd(ctr, 1);
    s_last = old == n - 1;
    if (s_last) atomicExch(ctr, 0);
  }
  __syncthreads();
  const bool last = s_last;
  if (last) __threadfence();
  return last;
}

}  // namespace i8r
