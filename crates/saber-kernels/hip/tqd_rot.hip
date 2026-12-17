// Multi-rot_in expert glue for native FITQ (rot_in in {128, 512} at Qwen 4 TP=2 ih = 256).
// FITQ format by Morrowmake (Apache-2.0); Saber Engine's own clean-room HIP kernels, built
// -ffp-contract=off (saber-kbuild's `tqd_rot` row).
//
// * `tqd_silu_r128_w8_t256`: wave-per-row gate_up inverse H_128 + SwiGLU + down H_128 + q8
//   (identical ABI to `tqd4_silu_w8_t256`; zero extra launches, zero P2P).
// * `tqd_silu_h512_pre_w8_t256`: phase 1 of the exact TP=2 cross-rank H_512 butterfly
//   (H_512 = 1/sqrt(2) * [[H_256, H_256], [H_256, -H_256]]): computes u_r = H_256(silu(g)*u*s_in)
//   as BF16 [pcap, 256] per rank.
// * `tqd_h512_xchg_q8_t256`: phase 2 of the exact TP=2 cross-rank H_512 butterfly: chunked
//   fine-grained P2P exchange of u_0 / u_1 across ranks -> y_0 = (u_0 + u_1)/sqrt(2) on rank 0,
//   y_1 = (u_0 - u_1)/sqrt(2) on rank 1 -> wave-per-row int8 quantize (Q, sc, sa).
#include <hip/hip_runtime.h>
#include "sar_prims.h"

namespace {

using u32 = unsigned int;

#define TQD_INV128 0.08838834764831845f
#define TQD_INV256 0.0625f
#define TQD_INV_SQRT2 0.7071067811865475f

__device__ __forceinline__ float sgnv(float v, const u32* __restrict__ bits, int i) {
  return ((bits[i >> 5] >> (i & 31)) & 1u) ? -v : v;
}

__device__ __forceinline__ float bf16f(unsigned short b) {
  return __uint_as_float((u32)b << 16);
}

__device__ __forceinline__ unsigned short bf16_rne(float f) {
  u32 u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (unsigned short)(u >> 16);
}

__device__ __forceinline__ int q8c(float v, float s) {
  return (int)fminf(fmaxf(rintf(__fdiv_rn(v, s)), -127.f), 127.f);
}

__device__ __forceinline__ float bfly(const float v, const int lane, const int m) {
  const float p = __shfl_xor(v, m, 32);
  return (lane & m) ? p - v : v + p;
}

__device__ __forceinline__ void bfly8(float (&v)[8]) {
#pragma unroll
  for (int h = 1; h < 8; h <<= 1)
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (!(j & h)) {
        const float a = v[j], c = v[j + h];
        v[j] = a + c;
        v[j + h] = a - c;
      }
}

__device__ __forceinline__ void silu_swiglu_wave(const int r, const unsigned short* __restrict__ G,
                                                 const u32* __restrict__ sig, const int rank,
                                                 float (&w)[8]) {
#pragma clang fp contract(off)
  const int lane = threadIdx.x & 31;
  const uint4 rg = *reinterpret_cast<const uint4*>(G + (size_t)r * 512 + 8 * lane);
  const uint4 ru = *reinterpret_cast<const uint4*>(G + (size_t)r * 512 + 256 + 8 * lane);
  const u32 wg[4] = {rg.x, rg.y, rg.z, rg.w}, wu[4] = {ru.x, ru.y, ru.z, ru.w};
  float g[8], u[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    g[j] = bf16f((unsigned short)((j & 1) ? (wg[j >> 1] >> 16) : (wg[j >> 1] & 0xFFFFu)));
    u[j] = bf16f((unsigned short)((j & 1) ? (wu[j >> 1] >> 16) : (wu[j >> 1] & 0xFFFFu)));
  }
  bfly8(g);
  bfly8(u);
#pragma unroll
  for (int m = 1; m < 16; m <<= 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      g[j] = bfly(g[j], lane, m);
      u[j] = bfly(u[j], lane, m);
    }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = 8 * lane + j;
    const float gv = sgnv(g[j] * TQD_INV128, sig, 256 * rank + i);
    const float uv = sgnv(u[j] * TQD_INV128, sig, 512 + 256 * rank + i);
    const float p = __fdiv_rn(gv, 1.f + expf(-gv)) * uv;
    w[j] = sgnv(p, sig + 96, 256 * rank + i);
  }
}

__device__ __forceinline__ void quant_row_wave(const int r, const float (&w)[8],
                                               signed char* __restrict__ Q,
                                               float* __restrict__ sc, int* __restrict__ sa) {
#pragma clang fp contract(off)
  const int lane = threadIdx.x & 31;
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(w[j]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  const float scl = fmaxf(__fdiv_rn(am, 127.f), 1e-30f);
  u32 lo = 0, hi = 0;
  int sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int q = q8c(w[j], scl);
    sum += q;
    if (j < 4) lo |= ((u32)q & 0xFFu) << (8 * j);
    else hi |= ((u32)q & 0xFFu) << (8 * (j - 4));
  }
  *reinterpret_cast<uint2*>(Q + (size_t)r * 256 + 8 * lane) = make_uint2(lo, hi);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
  if (lane == 0) {
    sc[r] = scl;
    sa[r] = sum;
  }
}

}  // namespace

// rot_in = 128: wave-per-row inverse gate_up H_128 + SwiGLU + down H_128 (two blocks of 128 per
// rank, skipping the m = 16 cross-half butterfly) + per-row int8 quantization.
extern "C" __global__ __launch_bounds__(256) void tqd_silu_r128_w8_t256(
    const unsigned short* __restrict__ G, const unsigned long long* __restrict__ xdn,
    const int* __restrict__ te, const int* __restrict__ t0, const int* __restrict__ tr,
    const int* __restrict__ meta, signed char* __restrict__ Q, float* __restrict__ sc,
    int* __restrict__ sa, int rank, int e_shared) {
#pragma clang fp contract(off)
  const int tile = blockIdx.x;
  if (tile >= meta[0]) return;
  const int e = te[tile];
  if (e == e_shared) return;
  const int row0 = t0[tile], M = tr[tile];
  const u32* __restrict__ sig = (const u32*)(uintptr_t)xdn[3 * (size_t)e + 2];
  const int lane = threadIdx.x & 31;
  for (int m = threadIdx.x >> 5; m < M; m += 8) {
    const int r = row0 + m;
    float w[8];
    silu_swiglu_wave(r, G, sig, rank, w);
    bfly8(w);
#pragma unroll
    for (int st = 1; st < 16; st <<= 1)
#pragma unroll
      for (int j = 0; j < 8; ++j) w[j] = bfly(w[j], lane, st);
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = w[j] * TQD_INV128;
    quant_row_wave(r, w, Q, sc, sa);
  }
}

// rot_in = 512 phase 1: wave-per-row inverse gate_up H_128 + SwiGLU + local H_256 -> BF16 U[r, 256].
extern "C" __global__ __launch_bounds__(256) void tqd_silu_h512_pre_w8_t256(
    const unsigned short* __restrict__ G, const unsigned long long* __restrict__ xdn,
    const int* __restrict__ te, const int* __restrict__ t0, const int* __restrict__ tr,
    const int* __restrict__ meta, unsigned short* __restrict__ U, int rank, int e_shared) {
#pragma clang fp contract(off)
  const int tile = blockIdx.x;
  if (tile >= meta[0]) return;
  const int e = te[tile];
  if (e == e_shared) return;
  const int row0 = t0[tile], M = tr[tile];
  const u32* __restrict__ sig = (const u32*)(uintptr_t)xdn[3 * (size_t)e + 2];
  const int lane = threadIdx.x & 31;
  for (int m = threadIdx.x >> 5; m < M; m += 8) {
    const int r = row0 + m;
    float w[8];
    silu_swiglu_wave(r, G, sig, rank, w);
    bfly8(w);
#pragma unroll
    for (int st = 1; st < 32; st <<= 1)
#pragma unroll
      for (int j = 0; j < 8; ++j) w[j] = bfly(w[j], lane, st);
    u32 pk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned short lo = bf16_rne(w[2 * j] * TQD_INV256);
      const unsigned short hi = bf16_rne(w[2 * j + 1] * TQD_INV256);
      pk[j] = (u32)lo | ((u32)hi << 16);
    }
    *reinterpret_cast<uint4*>(U + (size_t)r * 256 + 8 * lane) =
        make_uint4(pk[0], pk[1], pk[2], pk[3]);
  }
}

// rot_in = 512 phase 2: chunked fine-grained P2P butterfly + wave-per-row int8 quantize.
// Grid: [32, 1, 1] (fixed 32 blocks so per-block seq/flags advance in exact lockstep across calls),
// 256 threads (8 waves/block). Each chunk exchanges up to 2,048 rows (1 MiB) in alternating slots.
extern "C" __global__ __launch_bounds__(256) void tqd_h512_xchg_q8_t256(
    const int4* __restrict__ U, int4* __restrict__ peer_scratch,
    const int4* __restrict__ my_scratch, unsigned* __restrict__ peer_flags,
    const unsigned* __restrict__ my_flags, unsigned* __restrict__ seq,
    const int* __restrict__ meta, signed char* __restrict__ Q, float* __restrict__ sc,
    int* __restrict__ sa, int pcap, int stride16, int rank, int drain, int acq) {
#pragma clang fp contract(off)
  constexpr int CHUNK_ROWS = 2048;
  __shared__ sar::u32 bcast;
  const int sh0 = meta[2];
  const int n_rows = (sh0 >= 0 && sh0 < pcap) ? sh0 : pcap;
  if (n_rows <= 0) return;

  const int b = (int)blockIdx.x;
  const int nb = (int)gridDim.x;
  const int tid = (int)threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  for (int r_base = 0; r_base < n_rows; r_base += CHUNK_ROWS) {
    const int chunk = min(CHUNK_ROWS, n_rows - r_base);
    const int per_b = (chunk + nb - 1) / nb;
    const int b_lo = b * per_b;
    const int b_hi = min(b_lo + per_b, chunk);

    const sar::u32 s = sar::take_seq(seq, b, &bcast);
    const long so = (long)(s & 1u) * (long)stride16;
    int4* peer = peer_scratch + so;
    const int4* mine = my_scratch + so;

    for (int r_loc = b_lo + wave; r_loc < b_hi; r_loc += 8) {
      peer[(size_t)r_loc * 32 + lane] = U[(size_t)(r_base + r_loc) * 32 + lane];
    }

    sar::drain_and_sync(drain);
    if (tid == 0) sar::signal_wait(peer_flags + b, my_flags + b, s);
    __syncthreads();
    sar::acquire_opt(acq);

    for (int r_loc = b_lo + wave; r_loc < b_hi; r_loc += 8) {
      const int r = r_base + r_loc;
      const int4 a4 = U[(size_t)r * 32 + lane];
      const int4 p4 = mine[(size_t)r_loc * 32 + lane];
      const u32 aw[4] = {(u32)a4.x, (u32)a4.y, (u32)a4.z, (u32)a4.w};
      const u32 pw[4] = {(u32)p4.x, (u32)p4.y, (u32)p4.z, (u32)p4.w};
      float y[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const u32 ah = (j & 1) ? (aw[j >> 1] >> 16) : (aw[j >> 1] & 0xFFFFu);
        const u32 ph = (j & 1) ? (pw[j >> 1] >> 16) : (pw[j >> 1] & 0xFFFFu);
        const float av = sar::bf(ah);
        const float pv = sar::bf(ph);
        const float sum_or_diff = (rank == 0) ? (av + pv) : (pv - av);
        y[j] = sum_or_diff * TQD_INV_SQRT2;
      }
      quant_row_wave(r, y, Q, sc, sa);
    }
  }
}
