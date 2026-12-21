#!/usr/bin/env python3
"""Generate native EXL3 v2 routed-expert HIP kernels:
  - Universal (`exl3_moe.hip`, `exl3_moe_back.hip`, EXL3_MODE=0): all EXL3 codebooks (`mul1`, `mcg`,
    `3inst`) and any bitrate K in 1.5..8.0 (integer and .5 half-bits).
  - Specialized mul1 mixed-bitrate (`exl3_mul1.hip`, `exl3_mul1_back.hip`, EXL3_MODE=1): all `mul1`
    bitrates K in 1.5..8.0 (strips mcg/3inst/f16 dead code; includes `grid.x = 2` 256-col prefill,
    weight-stationary `w4n2` down-epi, and `GUT = 2` decode).
  - Specialized mul1 K=4 (`exl3_k4.hip`, `exl3_k4_back.hip`, EXL3_MODE=2): `mul1 K=4`-only fast path
    (<=120 VGPRs occ-12, hardware `EXL3_RSRC` buffer 64-bit 2-deep prefetch, 24-bit `v_mul_u32_u24`
    hash, `GUT = 2` decode, BF16-LDS + coalesced-Q `exl3_back_dn_epi`, 1-WG-per-projection `grid.x = 2`
    256-col prefill `gate_up`, and weight-stationary `w4n2` down-epi).

Drop-in plugin pairs for `XtierFormat::Exl3` (tag 6) exporting the `tqd4` / `tqd4_back` ABI so
Saber's fused ticket-ordered decode/tree-verify back half (with MACaQ shared expert and fused
P2P AllReduce push) and prefill pipeline execute at peak gfx1201 speed natively on EXL3 v2.

  python3 tools/gen_exl3_moe.py          (write)
  python3 tools/gen_exl3_moe.py --check  (fail if stale)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HIP = os.path.join(os.path.dirname(HERE), "crates", "saber-kernels", "hip")

EXL3_COMMON = r'''// ---- EXL3 v2 common primitives (mul1 q8 iu8-WMMA fast path + optional mcg/3inst f16 universal path) ----
#define EXL3_K4_ONLY (EXL3_MODE == 2)
#define EXL3_MUL1_ONLY (EXL3_MODE >= 1)

typedef unsigned u32;
typedef unsigned long long u64;
typedef unsigned long long u64_a4 __attribute__((aligned(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));

#define EXL3_RS 0.08838834764831845f        // 1 / sqrt(128)
#define EXL3_RS_INV127 0.0006959712413253421f // 1 / (127 * sqrt(128))
#define EXL3_KI 0.00676727294921875f        // fp16(0x1EEE)
#define EXL3_KB (-10.3828125f)              // fp16(0xC931)
#define EXL3_K4 (4.0f * EXL3_KI)            // 0.027069091796875f
#define EXL3_C0 (EXL3_KI * 1023.5f + EXL3_KB) // -3.4565086364746094f

__device__ __forceinline__ const void* exl3_uni_ptr(const void* p) {
  const u64 u = (u64)(uintptr_t)p;
  const u32 lo = (u32)__builtin_amdgcn_readfirstlane((int)(u & 0xFFFFFFFFull));
  const u32 hi = (u32)__builtin_amdgcn_readfirstlane((int)(u >> 32));
  return (const void*)(uintptr_t)(((u64)hi << 32) | (u64)lo);
}
#define EXL3_RSRC(p) __builtin_amdgcn_make_buffer_rsrc((void*)exl3_uni_ptr(p), (short)0, 0x7FFFFFF0, 0x31004000)

// LDS-scope workgroup barrier (FN31 law): synchronizes LDS without emitting `s_wait_loadcnt 0`,
// so in-flight global/buffer weight prefetches stay in flight across the barrier on gfx1201!
__device__ __forceinline__ void exl3_lds_bar() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ u64 exl3_ld64(const u32* p) {
  return *(const u64_a4*)p;
}
__device__ __forceinline__ unsigned short exl3_bf16_rne(float f) {
  u32 u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (unsigned short)(u >> 16);
}
__device__ __forceinline__ float exl3_bf16f(unsigned short b) {
  return __uint_as_float((u32)b << 16);
}

// GFX12 single-cycle DPP16 + permlanex16 butterfly xor (100% bit-exact to __shfl_xor, zero ds_bpermute/LDS).
__device__ __forceinline__ float exl3_dxor_f(float v, int o) {
  const int x = __builtin_bit_cast(int, v);
  int y;
  switch (o) {
    case 16: y = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false); break;
    case 8:  y = __builtin_amdgcn_update_dpp(x, x, 0x168, 0xf, 0xf, false); break;
    case 4:  y = __builtin_amdgcn_update_dpp(x, x, 0x164, 0xf, 0xf, false); break;
    case 2:  y = __builtin_amdgcn_update_dpp(x, x, 0x162, 0xf, 0xf, false); break;
    default: y = __builtin_amdgcn_update_dpp(x, x, 0x161, 0xf, 0xf, false); break;
  }
  return __builtin_bit_cast(float, y);
}
__device__ __forceinline__ int exl3_dxor_i(int x, int o) {
  switch (o) {
    case 16: return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
    case 8:  return __builtin_amdgcn_update_dpp(x, x, 0x168, 0xf, 0xf, false);
    case 4:  return __builtin_amdgcn_update_dpp(x, x, 0x164, 0xf, 0xf, false);
    case 2:  return __builtin_amdgcn_update_dpp(x, x, 0x162, 0xf, 0xf, false);
    default: return __builtin_amdgcn_update_dpp(x, x, 0x161, 0xf, 0xf, false);
  }
}

__device__ __forceinline__ float exl3_wmax(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, exl3_dxor_f(v, o));
  return v;
}
__device__ __forceinline__ int exl3_wsum(int v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += exl3_dxor_i(v, o);
  return v;
}

// Unscaled Sylvester 128-pt FWHT across one wave32 (lane owns [4*lane .. 4*lane + 3]). DPP16 + permlanex16, zero LDS.
__device__ __forceinline__ void exl3_had128_unscaled_wave(float (&v)[4], int lane) {
#pragma clang fp contract(off)
  {
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    v[0] = b0 + b2; v[2] = b0 - b2;
    v[1] = b1 + b3; v[3] = b1 - b3;
  }
#pragma unroll
  for (int k = 1; k < 32; k <<= 1) {
    const bool hi = (lane & k) != 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p = exl3_dxor_f(v[j], k);
      v[j] = hi ? (p - v[j]) : (v[j] + p);
    }
  }
}

// 2-row interleaved unscaled Sylvester 128-pt FWHT across one wave32 (DPP16 + permlanex16).
__device__ __forceinline__ void exl3_had128_unscaled_pair(float (&v0)[4], float (&v1)[4], int lane) {
#pragma clang fp contract(off)
  {
    const float a0 = v0[0], a1 = v0[1], a2 = v0[2], a3 = v0[3];
    const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    v0[0] = b0 + b2; v0[2] = b0 - b2;
    v0[1] = b1 + b3; v0[3] = b1 - b3;
  }
  {
    const float a0 = v1[0], a1 = v1[1], a2 = v1[2], a3 = v1[3];
    const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    v1[0] = b0 + b2; v1[2] = b0 - b2;
    v1[1] = b1 + b3; v1[3] = b1 - b3;
  }
#pragma unroll
  for (int k = 1; k < 32; k <<= 1) {
    const bool hi = (lane & k) != 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p0 = exl3_dxor_f(v0[j], k);
      const float p1 = exl3_dxor_f(v1[j], k);
      v0[j] = hi ? (p0 - v0[j]) : (v0[j] + p0);
      v1[j] = hi ? (p1 - v1[j]) : (v1[j] + p1);
    }
  }
}

// Orthonormal 128-pt FWHT across one wave32.
__device__ __forceinline__ void exl3_had128_wave(float (&v)[4], int lane) {
#pragma clang fp contract(off)
  exl3_had128_unscaled_wave(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= EXL3_RS;
}

// 2-row interleaved orthonormal 128-pt FWHT across one wave32.
__device__ __forceinline__ void exl3_had128_pair(float (&v0)[4], float (&v1)[4], int lane) {
#pragma clang fp contract(off)
  exl3_had128_unscaled_pair(v0, v1, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v0[j] *= EXL3_RS;
    v1[j] *= EXL3_RS;
  }
}

// Swap lanes 1<->2 inside each 4-lane (16-byte) k-tile so `hh=0` owns bytes 0..7 ([0..3, 8..11]) and
// `hh=1` owns bytes 8..15 ([4..7, 12..15]), turning every `exl3_bfragq` into a single 64-bit load (`ds_load_b64`).
__device__ __forceinline__ int exl3_swz_lane(int lane) {
  return (lane & ~3) | ((lane & 1) << 1) | ((lane & 2) >> 1);
}

// Quantize one wave's 128 unscaled FWHT floats into swizzled signed int8 `dst[128]` + scale (folding EXL3_RS) + row sum.
// Uses ONE division (`127 / m`) instead of two (`m / 127` + `1 / sc`) and branchless `fminf`/`fmaxf` clamping.
__device__ __forceinline__ void exl3_q8_wave_rs(const float (&v)[4], signed char* dst, float& sc_out,
                                                int& sum_out, int lane) {
#pragma clang fp contract(off)
  float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  m = exl3_wmax(m);
  const bool nz = m > 0.f;
  const float sc = nz ? (m * EXL3_RS_INV127) : 1.f;
  const float inv = nz ? __fdiv_rn(127.f, m) : 1.f;
  int qs = 0;
  u32 pk = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int q = (int)__builtin_rintf(fminf(fmaxf(v[j] * inv, -127.f), 127.f));
    qs += q;
    pk |= ((u32)q & 0xFFu) << (8 * j);
  }
  *(u32*)(dst + 4 * exl3_swz_lane(lane)) = pk;
  sc_out = sc;
  sum_out = exl3_wsum(qs);
}

// ---- EXL3 meta decoding ----
__device__ __forceinline__ u32 exl3_read_u32_uni(const char* p) {
  return (u32)__builtin_amdgcn_readfirstlane((int)(*(const u32*)p));
}
struct Exl3Proj {
  const u32* tr;
  u32 k2;
  u32 w_u32;
  u32 cb;
};
__device__ __forceinline__ Exl3Proj exl3_gu_proj(const char* rec0, const char* meta, bool is_up) {
  Exl3Proj p;
#if EXL3_K4_ONLY
  const u32 up_off = is_up ? exl3_read_u32_uni(meta + 16u) : 0u;
  p.tr = (const u32*)(rec0 + up_off);
  p.k2 = 8u;
  p.cb = 2u;
  p.w_u32 = 32u;
#else
  const u32 fl = exl3_read_u32_uni(meta + 12u);
  const u32 up_off = exl3_read_u32_uni(meta + 16u);
  if (is_up) {
    p.tr = (const u32*)(rec0 + up_off);
    p.k2 = (fl >> 5) & 31u;
    p.cb = EXL3_MUL1_ONLY ? 2u : ((fl >> 17) & 3u);
    p.w_u32 = exl3_read_u32_uni(meta + 24u);
  } else {
    p.tr = (const u32*)rec0;
    p.k2 = fl & 31u;
    p.cb = EXL3_MUL1_ONLY ? 2u : ((fl >> 15) & 3u);
    p.w_u32 = exl3_read_u32_uni(meta + 20u);
  }
#endif
  return p;
}
__device__ __forceinline__ Exl3Proj exl3_dn_proj(const char* meta) {
  Exl3Proj p;
  p.tr = (const u32*)(meta + 256u);
#if EXL3_K4_ONLY
  p.k2 = 8u;
  p.cb = 2u;
  p.w_u32 = 32u;
#else
  const u32 fl = exl3_read_u32_uni(meta + 12u);
  p.k2 = (fl >> 10) & 31u;
  p.cb = EXL3_MUL1_ONLY ? 2u : ((fl >> 19) & 3u);
  p.w_u32 = exl3_read_u32_uni(meta + 28u);
#endif
  return p;
}

// ---- EXL3 codebook & fragment decoders ----
// Full-rate 24-bit GFX12 hash: s < 2^16 => (s << 8) * 0x83DCD1 + s * 0x2D == s * 0x83DCD12D (mod 2^32) bit-exact!
__device__ __forceinline__ u32 exl3_hash24(u32 s) {
  u32 m, h;
  asm volatile("v_mul_u32_u24 %0, %1, %2" : "=v"(m) : "s"(0x2Du), "v"(s));
  asm volatile("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(h) : "v"(s << 8), "s"(0x83DCD1u), "v"(m));
  return h;
}
__device__ __forceinline__ u32 exl3_cbq_pair(u32 ha, u32 hb) {
  u32 acc = __builtin_amdgcn_sad_u8(ha, 0u, 0x00020002u);
  acc = __builtin_amdgcn_sad_hi_u8(hb, 0u, acc);
  return acc >> 2;
}
__device__ __forceinline__ u32 exl3_cbq_one(u32 h) {
  return (__builtin_amdgcn_sad_u8(h, 0u, 2u) >> 2) & 0xFFu;
}
#if !EXL3_MUL1_ONLY
__device__ __forceinline__ _Float16 exl3_cbf_one(u32 st, u32 cb) {
  if (cb == 2u) {
    const u32 h = exl3_hash24(st);
    const u32 acc = __builtin_amdgcn_sad_u8(h, 0u, 0x6400u);
    const _Float16 hv = __builtin_bit_cast(_Float16, (unsigned short)acc);
    const _Float16 ki = __builtin_bit_cast(_Float16, (unsigned short)0x1EEEu);
    const _Float16 kb = __builtin_bit_cast(_Float16, (unsigned short)0xC931u);
    return hv * ki + kb;
  }
  u32 x = (cb == 1u) ? (st * 0xCBAC1FEDu) : (st * 89226354u + 64248484u);
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const _Float16 lo = __builtin_bit_cast(_Float16, (unsigned short)(x & 0xFFFFu));
  const _Float16 hi = __builtin_bit_cast(_Float16, (unsigned short)(x >> 16));
  return lo + hi;
}
#endif

// Specialized K=4 lane plan with pre-scaled byte offsets for GFX12 hardware buffer loads (`raw_buffer_load_b64`).
struct Exl3PlanK4 {
  u32 boff[2], sh[2];
  bool wrap[2];
  __device__ __forceinline__ explicit Exl3PlanK4(int lane) {
    const int n = lane & 15, hh = lane >> 4, base = 32 * (n & 7) + 4 * (n >> 3) + 16 * hh;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int E = 4 * (base + 8 * r + 4), q = (E - 1) >> 5;
      sh[r] = (u32)(32 * (q + 1) - E);
      wrap[r] = (q == 0);
      boff[r] = (q == 0) ? 0u : (u32)(q - 1) * 4u;
    }
  }
};

__device__ __forceinline__ void exl3_ld_k4_buf(__amdgpu_buffer_rsrc_t rs, int soff, const Exl3PlanK4& P,
                                               u64& r0, u64& r1, u32& w31) {
  r0 = __builtin_bit_cast(u64, __builtin_amdgcn_raw_buffer_load_b64(rs, (int)P.boff[0], soff, 0));
  r1 = __builtin_bit_cast(u64, __builtin_amdgcn_raw_buffer_load_b64(rs, (int)P.boff[1], soff, 0));
  w31 = __builtin_amdgcn_raw_buffer_load_b32(rs, 124, soff, 0);
}

__device__ __forceinline__ void exl3_hash4_k4(u32 w0, u32 w1, u32 s, u32 (&h)[4]) {
  const u32 lo = __builtin_amdgcn_alignbit(w0, w1, s);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const u32 st = __builtin_amdgcn_ubfe(lo, 4u * (3 - i), 16u);
    h[i] = exl3_hash24(st);
  }
}

__device__ __forceinline__ v2i exl3_fragq_k4_loaded(u32 w31, u64 r0, u64 r1, const Exl3PlanK4& P) {
  u32 a0 = (u32)r0, b0 = (u32)(r0 >> 32);
  u32 a1 = (u32)r1, b1 = (u32)(r1 >> 32);
  if (P.wrap[0]) { b0 = a0; a0 = w31; }
  if (P.wrap[1]) { b1 = a1; a1 = w31; }
  u32 h[4];
  exl3_hash4_k4(a0, b0, P.sh[0], h);
  const u32 q01a = exl3_cbq_pair(h[0], h[1]);
  const u32 q23a = exl3_cbq_pair(h[2], h[3]);
  exl3_hash4_k4(a1, b1, P.sh[1], h);
  const u32 q01b = exl3_cbq_pair(h[0], h[1]);
  const u32 q23b = exl3_cbq_pair(h[2], h[3]);
  v2i r;
  r[0] = (int)__builtin_amdgcn_perm(q01b, q01a, 0x06040200u);
  r[1] = (int)__builtin_amdgcn_perm(q23b, q23a, 0x06040200u);
  return r;
}

#if !EXL3_K4_ONLY
// Universal 16-bit circular state extractor for ANY bitrate k2 = 2*K in [3..16] (integer or .5)
__device__ __forceinline__ u32 exl3_state_at(const u32* __restrict__ t, u32 w_u32, u32 k2, u32 pos) {
  const u32 E = ((pos + 1u) * k2 + 1u) >> 1;
  const u32 q = (E - 1u) >> 5;
  const u32 sh = 32u * (q + 1u) - E;
  const u32 pq = (q == 0u) ? (w_u32 - 1u) : (q - 1u);
  return __builtin_amdgcn_alignbit(t[pq], t[q], sh) & 0xFFFFu;
}

__device__ __noinline__ v2i exl3_fragq_gen(const u32* __restrict__ t, u32 w_u32, u32 k2, int lane) {
  const int n = lane & 15, hh = lane >> 4, base = 32 * (n & 7) + 4 * (n >> 3) + 16 * hh;
  const u32 p0[4] = {(u32)base, (u32)(base + 1), (u32)(base + 8), (u32)(base + 9)};
  const u32 p1[4] = {(u32)(base + 2), (u32)(base + 3), (u32)(base + 10), (u32)(base + 11)};
  u32 h0[4], h1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h0[i] = exl3_hash24(exl3_state_at(t, w_u32, k2, p0[i]));
    h1[i] = exl3_hash24(exl3_state_at(t, w_u32, k2, p1[i]));
  }
  const u32 q01a = exl3_cbq_pair(h0[0], h0[1]);
  const u32 q23a = exl3_cbq_pair(h0[2], h0[3]);
  const u32 q01b = exl3_cbq_pair(h1[0], h1[1]);
  const u32 q23b = exl3_cbq_pair(h1[2], h1[3]);
  v2i r;
  r[0] = (int)__builtin_amdgcn_perm(q23a, q01a, 0x06040200u);
  r[1] = (int)__builtin_amdgcn_perm(q23b, q01b, 0x06040200u);
  return r;
}
#endif

#if !EXL3_MUL1_ONLY
__device__ __forceinline__ v8h exl3_fragf_gen(const u32* __restrict__ t, u32 w_u32, u32 k2, u32 cb, int lane) {
  const int n = lane & 15, hh = lane >> 4, base = 32 * (n & 7) + 4 * (n >> 3) + 16 * hh;
  const u32 ps[8] = {
    (u32)base, (u32)(base + 1), (u32)(base + 8), (u32)(base + 9),
    (u32)(base + 2), (u32)(base + 3), (u32)(base + 10), (u32)(base + 11),
  };
  v8h out;
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = exl3_cbf_one(exl3_state_at(t, w_u32, k2, ps[i]), cb);
  return out;
}
#endif

// Single 64-bit load (`ds_load_b64` / `global_load_b64`) from lane-swizzled int8 k-tile (`row` 8-byte aligned).
__device__ __forceinline__ v2i exl3_bfragq(const signed char* row) {
  return *reinterpret_cast<const v2i*>(row);
}
#if !EXL3_MUL1_ONLY
__device__ __forceinline__ v8h exl3_bfragf(const _Float16* row) {
  union { u64 w[2]; v8h f; } x;
  x.w[0] = *(const u64*)(row);
  x.w[1] = *(const u64*)(row + 8);
  return x.f;
}
#endif
__device__ __forceinline__ v8i exl3_mmaq(v2i a, v2i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, true, b, c, false);
}
#if !EXL3_MUL1_ONLY
__device__ __forceinline__ v8f exl3_mmaf(v8h a, v8h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#endif

// Vectorized load of 4 contiguous _Float16 values via one 64-bit load (`uint2`).
__device__ __forceinline__ void exl3_ld_f16x4(const _Float16* p, float (&dst)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  union { u32 u; _Float16 h[2]; } lo = {raw.x}, hi = {raw.y};
  dst[0] = (float)lo.h[0]; dst[1] = (float)lo.h[1];
  dst[2] = (float)hi.h[0]; dst[3] = (float)hi.h[1];
}

// Vectorized load of 8 contiguous _Float16 values via one 128-bit load (`uint4`).
__device__ __forceinline__ void exl3_ld_f16x8(const _Float16* p, float (&dst)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const u32 ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    union { u32 u; _Float16 h[2]; } u2 = {ws[j]};
    dst[2 * j] = (float)u2.h[0];
    dst[2 * j + 1] = (float)u2.h[1];
  }
}

__device__ __forceinline__ u32 exl3_pack4_i8(int q0, int q1, int q2, int q3) {
  const u32 t0 = __builtin_amdgcn_perm((u32)q1, (u32)q0, 0x00000400u);
  const u32 t1 = __builtin_amdgcn_perm((u32)q3, (u32)q2, 0x00000400u);
  return __builtin_amdgcn_perm(t1, t0, 0x05040100u);
}

// 16-lane half-wave unscaled 128-pt Sylvester FWHT (8 elems/lane: pure single-cycle DPP16 o=1,2,4,8, ZERO permlanex16!).
__device__ __forceinline__ void exl3_had128_unscaled_hw16(float (&v)[8], int hl) {
#pragma clang fp contract(off)
#pragma unroll
  for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (!(j & h)) {
        const float a = v[j], c = v[j + h];
        v[j] = a + c;
        v[j + h] = a - c;
      }
    }
  }
#pragma unroll
  for (int k = 1; k < 16; k <<= 1) {
    const bool hi = (hl & k) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = exl3_dxor_f(v[j], k);
      v[j] = hi ? (p - v[j]) : (v[j] + p);
    }
  }
}

// Stage 128-pt rotated gate_up activation tile for up to `nrows` (<= 256) tokens in k-block `kb` (0..15).
// Runs 2 independent 16-lane half-waves per wave32 (32 rows in parallel for NW=16!):
//   - Single 128-bit `raw_buffer_load_b128` per row for X_bf16 + single 128-bit `uint4` load for suh,
//   - Pure DPP16-only FWHT + wmax + wsum (ZERO `permlanex16`!),
//   - Hardware `v_perm_b32` q8 byte packing + zero-bank-conflict lane-swizzled q8 store!
template <int NW, bool USE_Q8, int QSTR = 128, bool PIPE = false, typename TokF>
__device__ __forceinline__ void exl3_stage_gu_kblock_fn(
    const unsigned short* __restrict__ X_bf16, TokF&& tok_of, int nrows,
    const _Float16* __restrict__ suh, int kb, signed char* sq, _Float16* sf, float* sb_sc, int* sb_sum) {
#pragma clang fp contract(off)
  const int tid = threadIdx.x, hw_id = tid >> 4, hl = tid & 15;
  if (hw_id >= nrows) return;
  const int kbase = kb * 128 + 8 * hl;
  const uint4 su_pk = *reinterpret_cast<const uint4*>(suh + kbase);
  const u32 su_w[4] = {su_pk.x, su_pk.y, su_pk.z, su_pk.w};
  const __amdgpu_buffer_rsrc_t xrs = EXL3_RSRC(X_bf16);
  const int x_soff = kb * 256;
  const int x_lane = hl * 16;
  const int kt = hl >> 1, part = hl & 1;
  uint4 raw = {};
  if constexpr (PIPE) {
    raw = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(xrs, tok_of(hw_id) * 4096 + x_lane, x_soff, 0));
  }
  for (int m = hw_id; m < nrows; m += 2 * NW) {
    uint4 nraw = {};
    if constexpr (PIPE) {
      // Branchless prefetch (caller guarantees tok_of(0) valid): avoids exec_lo divergence so loads overlap!
      const int nm = (m + 2 * NW < nrows) ? (m + 2 * NW) : 0;
      nraw = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(xrs, tok_of(nm) * 4096 + x_lane, x_soff, 0));
    } else {
      raw = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(xrs, tok_of(m) * 4096 + x_lane, x_soff, 0));
    }
    const u32 rw[4] = {raw.x, raw.y, raw.z, raw.w};
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      union { u32 u; _Float16 h[2]; } su2 = {su_w[j]};
      v[2 * j] = exl3_bf16f((unsigned short)(rw[j] & 0xFFFFu)) * (float)su2.h[0];
      v[2 * j + 1] = exl3_bf16f((unsigned short)(rw[j] >> 16)) * (float)su2.h[1];
    }
    exl3_had128_unscaled_hw16(v, hl);
    if constexpr (USE_Q8) {
      float am = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(v[j]));
#pragma unroll
      for (int o = 8; o; o >>= 1) am = fmaxf(am, exl3_dxor_f(am, o));
      const bool nz = am > 0.f;
      const float sc = nz ? (am * EXL3_RS_INV127) : 1.f;
      const float inv = nz ? (127.f * __builtin_amdgcn_rcpf(am)) : 1.f;
      int q[8];
      int qs = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = (int)__builtin_rintf(fminf(fmaxf(v[j] * inv, -127.f), 127.f));
        qs += q[j];
      }
      const u32 pk0 = exl3_pack4_i8(q[0], q[1], q[2], q[3]);
      const u32 pk1 = exl3_pack4_i8(q[4], q[5], q[6], q[7]);
      signed char* dst = sq + m * QSTR + kt * 16 + 4 * part;
      *(u32*)(dst) = pk0;
      *(u32*)(dst + 8) = pk1;
#pragma unroll
      for (int o = 8; o; o >>= 1) qs += exl3_dxor_i(qs, o);
      if (hl == 0) { sb_sc[m] = sc; sb_sum[m] = qs; }
    } else {
#if !EXL3_MUL1_ONLY
      _Float16* d0 = sf + m * 128 + 8 * hl;
#pragma unroll
      for (int j = 0; j < 8; ++j) d0[j] = (_Float16)(v[j] * EXL3_RS);
#else
      (void)sf;
#endif
    }
    if constexpr (PIPE) raw = nraw;
  }
}

template <int NW, bool USE_Q8, int QSTR = 128>
__device__ __forceinline__ void exl3_stage_gu_kblock(
    const unsigned short* __restrict__ X_bf16, const int* __restrict__ rows, int r0, int nrows,
    const _Float16* __restrict__ suh, int kb, signed char* sq, _Float16* sf, float* sb_sc, int* sb_sum) {
  exl3_stage_gu_kblock_fn<NW, USE_Q8, QSTR>(
      X_bf16, [&](int m) { return rows[r0 + m]; }, nrows, suh, kb, sq, sf, sb_sc, sb_sum);
}

// Preloaded SiLU aux vectors (svg, svu, sud) per wave so prefill tiles load aux ONCE across all M rows.
template <int IH = 256>
struct Exl3SiluAux {
  static constexpr int NB = IH / 128;
  float svg[NB][4], svu[NB][4], sud[NB][4];
  __device__ __forceinline__ explicit Exl3SiluAux(const _Float16* __restrict__ aux, int lane) {
    const _Float16* p_svg = aux;
    const _Float16* p_svu = aux + IH;
    const _Float16* p_sud = aux + 2 * IH;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int off = b * 128 + 4 * lane;
      exl3_ld_f16x4(p_svg + off, svg[b]);
      exl3_ld_f16x4(p_svu + off, svu[b]);
      exl3_ld_f16x4(p_sud + off, sud[b]);
    }
  }
};

// EXL3 SiLU + down-input rotation for ONE route row `rr` using preloaded `Exl3SiluAux` and prefetched `G` loads.
template <int IH = 256>
__device__ __forceinline__ void exl3_silu_row_wave_aux_loaded(
    int rr, const uint2 (&rg)[IH / 128], const uint2 (&ru)[IH / 128], const Exl3SiluAux<IH>& A,
    signed char* __restrict__ Q, float* __restrict__ QS, int* __restrict__ SAD) {
#pragma clang fp contract(off)
  constexpr int NB = IH / 128;
  const int lane = threadIdx.x & 31;
  float hr[NB][4];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    float vg[4] = {exl3_bf16f((unsigned short)(rg[b].x & 0xFFFFu)), exl3_bf16f((unsigned short)(rg[b].x >> 16)),
                   exl3_bf16f((unsigned short)(rg[b].y & 0xFFFFu)), exl3_bf16f((unsigned short)(rg[b].y >> 16))};
    float vu[4] = {exl3_bf16f((unsigned short)(ru[b].x & 0xFFFFu)), exl3_bf16f((unsigned short)(ru[b].x >> 16)),
                   exl3_bf16f((unsigned short)(ru[b].y & 0xFFFFu)), exl3_bf16f((unsigned short)(ru[b].y >> 16))};
    exl3_had128_pair(vg, vu, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g = vg[j] * A.svg[b][j];
      const float u = vu[j] * A.svu[b][j];
      const float h = (g * __builtin_amdgcn_rcpf(1.f + __expf(-g))) * u;
      hr[b][j] = h * A.sud[b][j];
    }
  }
#pragma unroll
  for (int b = 0; b < NB; b += 2) exl3_had128_unscaled_pair(hr[b], hr[b + 1], lane);
  float am = 0.f;
#pragma unroll
  for (int b = 0; b < NB; ++b) {
#pragma unroll
    for (int j = 0; j < 4; ++j) am = fmaxf(am, fabsf(hr[b][j]));
  }
  const float am_max = exl3_wmax(am);
  const float sc = fmaxf(am_max * EXL3_RS_INV127, 1e-30f);
  const float inv = am_max > 0.f ? (127.f * __builtin_amdgcn_rcpf(am_max)) : 1.f;
  const int swz_off = 4 * exl3_swz_lane(lane);
  int qs = 0;
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    int q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      q[j] = (int)__builtin_rintf(fminf(fmaxf(hr[b][j] * inv, -127.f), 127.f));
      qs += q[j];
    }
    *(u32*)(Q + (size_t)rr * IH + b * 128 + swz_off) = exl3_pack4_i8(q[0], q[1], q[2], q[3]);
  }
  qs = exl3_wsum(qs);
  if (lane == 0) {
    QS[rr] = sc;
    SAD[rr] = qs;
  }
}

template <int IH = 256>
__device__ __forceinline__ void exl3_silu_row_wave_aux(
    int rr, const unsigned short* __restrict__ G, const Exl3SiluAux<IH>& A,
    signed char* __restrict__ Q, float* __restrict__ QS, int* __restrict__ SAD) {
  constexpr int NB = IH / 128;
  const int lane = threadIdx.x & 31;
  uint2 rg[NB], ru[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const int off = b * 128 + 4 * lane;
    rg[b] = *reinterpret_cast<const uint2*>(G + (size_t)rr * (2 * IH) + off);
    ru[b] = *reinterpret_cast<const uint2*>(G + (size_t)rr * (2 * IH) + IH + off);
  }
  exl3_silu_row_wave_aux_loaded<IH>(rr, rg, ru, A, Q, QS, SAD);
}

template <int IH = 256>
__device__ __forceinline__ void exl3_silu_tile_pipelined(
    int row0, int M, const unsigned short* __restrict__ G, const Exl3SiluAux<IH>& A,
    signed char* __restrict__ Q, float* __restrict__ QS, int* __restrict__ SAD) {
  constexpr int NB = IH / 128;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (wave >= M) return;
  auto ld_row = [&](int rr, uint2 (&rg)[NB], uint2 (&ru)[NB]) {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int off = b * 128 + 4 * lane;
      rg[b] = *reinterpret_cast<const uint2*>(G + (size_t)rr * (2 * IH) + off);
      ru[b] = *reinterpret_cast<const uint2*>(G + (size_t)rr * (2 * IH) + IH + off);
    }
  };
  uint2 rg[NB], ru[NB];
  ld_row(row0 + wave, rg, ru);
  for (int m = wave; m < M; m += 8) {
    uint2 nrg[NB], nru[NB];
    const int nm = (m + 8 < M) ? (m + 8) : wave;
    ld_row(row0 + nm, nrg, nru);
    exl3_silu_row_wave_aux_loaded<IH>(row0 + m, rg, ru, A, Q, QS, SAD);
#pragma unroll
    for (int b = 0; b < NB; ++b) { rg[b] = nrg[b]; ru[b] = nru[b]; }
  }
}

// EXL3 SiLU + down-input rotation for ONE route row `rr` (decode fused back-half: keeps VGPR footprint low).
template <int IH = 256>
__device__ __forceinline__ void exl3_silu_row_wave(
    int rr, const unsigned short* __restrict__ G, const _Float16* __restrict__ aux,
    signed char* __restrict__ Q, float* __restrict__ QS, int* __restrict__ SAD) {
#pragma clang fp contract(off)
  constexpr int NB = IH / 128;
  const int lane = threadIdx.x & 31;
  const _Float16* svg = aux;
  const _Float16* svu = aux + IH;
  const _Float16* sud = aux + 2 * IH;
  float hr[NB][4];
#pragma unroll 2
  for (int b = 0; b < NB; ++b) {
    const int off = b * 128 + 4 * lane;
    const uint2 rg = *reinterpret_cast<const uint2*>(G + (size_t)rr * (2 * IH) + off);
    const uint2 ru = *reinterpret_cast<const uint2*>(G + (size_t)rr * (2 * IH) + IH + off);
    float vg[4] = {exl3_bf16f((unsigned short)(rg.x & 0xFFFFu)), exl3_bf16f((unsigned short)(rg.x >> 16)),
                   exl3_bf16f((unsigned short)(rg.y & 0xFFFFu)), exl3_bf16f((unsigned short)(rg.y >> 16))};
    float vu[4] = {exl3_bf16f((unsigned short)(ru.x & 0xFFFFu)), exl3_bf16f((unsigned short)(ru.x >> 16)),
                   exl3_bf16f((unsigned short)(ru.y & 0xFFFFu)), exl3_bf16f((unsigned short)(ru.y >> 16))};
    float sg[4], su[4], sd[4];
    exl3_ld_f16x4(svg + off, sg);
    exl3_ld_f16x4(svu + off, su);
    exl3_ld_f16x4(sud + off, sd);
    exl3_had128_pair(vg, vu, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g = vg[j] * sg[j];
      const float u = vu[j] * su[j];
      const float h = (g * __builtin_amdgcn_rcpf(1.f + __expf(-g))) * u;
      hr[b][j] = h * sd[j];
    }
  }
#pragma unroll
  for (int b = 0; b < NB; b += 2) exl3_had128_unscaled_pair(hr[b], hr[b + 1], lane);
  float am = 0.f;
#pragma unroll
  for (int b = 0; b < NB; ++b) {
#pragma unroll
    for (int j = 0; j < 4; ++j) am = fmaxf(am, fabsf(hr[b][j]));
  }
  const float am_max = exl3_wmax(am);
  const float sc = fmaxf(am_max * EXL3_RS_INV127, 1e-30f);
  const float inv = am_max > 0.f ? (127.f * __builtin_amdgcn_rcpf(am_max)) : 1.f;
  const int swz_off = 4 * exl3_swz_lane(lane);
  int qs = 0;
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    int q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      q[j] = (int)__builtin_rintf(fminf(fmaxf(hr[b][j] * inv, -127.f), 127.f));
      qs += q[j];
    }
    *(u32*)(Q + (size_t)rr * IH + b * 128 + swz_off) = exl3_pack4_i8(q[0], q[1], q[2], q[3]);
  }
  qs = exl3_wsum(qs);
  if (lane == 0) {
    QS[rr] = sc;
    SAD[rr] = qs;
  }
}

// EXL3 down output epilogue for ONE route row `y[2048]` (1 wave32, zero barriers).
__device__ __forceinline__ void exl3_epi_row_wave(unsigned short* __restrict__ y,
                                                  const _Float16* __restrict__ svd) {
#pragma clang fp contract(off)
  const int lane = threadIdx.x & 31;
#pragma unroll 2
  for (int nb = 0; nb < 16; ++nb) {
    const int n0 = nb * 128 + 4 * lane;
    const uint2 r2 = *reinterpret_cast<const uint2*>(y + n0);
    float v[4] = {exl3_bf16f((unsigned short)(r2.x & 0xFFFFu)), exl3_bf16f((unsigned short)(r2.x >> 16)),
                  exl3_bf16f((unsigned short)(r2.y & 0xFFFFu)), exl3_bf16f((unsigned short)(r2.y >> 16))};
    exl3_had128_wave(v, lane);
    u32 w[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float a = v[2 * j] * (float)svd[n0 + 2 * j];
      const float b = v[2 * j + 1] * (float)svd[n0 + 2 * j + 1];
      w[j] = (u32)exl3_bf16_rne(a) | ((u32)exl3_bf16_rne(b) << 16);
    }
    *reinterpret_cast<uint2*>(y + n0) = make_uint2(w[0], w[1]);
  }
}

// Core EXL3 gate_up 1-n-tile GEMM (legacy / non-folded path, 1 n-tile `nt` in 0..(2*IH/16-1), NW = 4 or 8).
template <int NW, int IH = 256>
__device__ __forceinline__ void exl3_gu_ntile_impl(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab,
    const int* __restrict__ rows, const unsigned short* __restrict__ X_bf16,
    unsigned short* __restrict__ Y, int nt, int item) {
  constexpr int N_NT = IH / 16;
  __shared__ union {
    signed char q[128 * 128];
#if !EXL3_MUL1_ONLY
    _Float16 f[64 * 128];
#endif
  } act;
  __shared__ float sb_sc[64];
  __shared__ int sb_sum[64];
  __shared__ float rbuf[NW][16 * 16];

  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt <= 0) return;
  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* rec0 = (const char*)(uintptr_t)recs[us];
  const _Float16* suh_all = (const _Float16*)(uintptr_t)recs[us + 1];
  const char* meta = (const char*)(uintptr_t)recs[us + 2];

  const bool is_up = nt >= N_NT;
  const int nt_l = is_up ? (nt - N_NT) : nt;
  const Exl3Proj P = exl3_gu_proj(rec0, meta, is_up);
  const _Float16* suh = is_up ? (suh_all + 2048) : suh_all;
  const u32* w_nt = P.tr + (size_t)nt_l * 128u * P.w_u32;

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int tok = lane & 15, hh = lane >> 4;
#if EXL3_K4_ONLY
  constexpr bool use_q8 = true;
  constexpr bool fast_k4 = true;
#elif EXL3_MUL1_ONLY
  constexpr bool use_q8 = true;
  const bool fast_k4 = (P.k2 == 8u);
#else
  const bool use_q8 = (P.cb == 2u);
  const bool fast_k4 = use_q8 && (P.k2 == 8u);
#endif
  const Exl3PlanK4 Pk4(lane);
  const __amdgpu_buffer_rsrc_t wrs = EXL3_RSRC(w_nt);

  const int ntb = (cnt + 15) >> 4;
  if (ntb == 1) {
    v8f acc = {};
    const int m_cl = tok < cnt ? tok : 0;
    if (use_q8) {
      const int kpb = 16 / NW;
      const int kb0 = wave * kpb;
      signed char* wq = act.q + wave * 16 * 128;
      for (int dk = 0; dk < kpb; ++dk) {
        const int kb = kb0 + dk;
        const int kbase = kb * 128 + 4 * lane;
        float su[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) su[j] = (float)suh[kbase + j];
        float wsc[16];
        int wsum[16];
        for (int m = 0; m < cnt; ++m) {
          const unsigned short* xr = X_bf16 + (size_t)rows[r0 + m] * 2048 + kbase;
          const uint2 raw = *reinterpret_cast<const uint2*>(xr);
          float v[4] = {
            exl3_bf16f((unsigned short)(raw.x & 0xFFFFu)) * su[0],
            exl3_bf16f((unsigned short)(raw.x >> 16)) * su[1],
            exl3_bf16f((unsigned short)(raw.y & 0xFFFFu)) * su[2],
            exl3_bf16f((unsigned short)(raw.y >> 16)) * su[3],
          };
          exl3_had128_unscaled_wave(v, lane);
          exl3_q8_wave_rs(v, wq + m * 128, wsc[m], wsum[m], lane);
        }
        v8i ai = {};
        if (fast_k4) {
          u64 ra0, ra1; u32 w31;
          exl3_ld_k4_buf(wrs, kb * 1024, Pk4, ra0, ra1, w31);
#pragma unroll
          for (int kt = 0; kt < 8; ++kt) {
            u64 na0 = 0, na1 = 0; u32 nw31 = 0;
            if (kt + 1 < 8) exl3_ld_k4_buf(wrs, kb * 1024 + (kt + 1) * 128, Pk4, na0, na1, nw31);
            const v2i af = exl3_fragq_k4_loaded(w31, ra0, ra1, Pk4);
            const v2i bf = exl3_bfragq(wq + m_cl * 128 + kt * 16 + 8 * hh);
            ai = exl3_mmaq(af, bf, ai);
            ra0 = na0; ra1 = na1; w31 = nw31;
          }
        } else {
#if !EXL3_K4_ONLY
#pragma unroll
          for (int kt = 0; kt < 8; ++kt) {
            const u32* t = w_nt + (size_t)(kb * 8 + kt) * P.w_u32;
            const v2i af = exl3_fragq_gen(t, P.w_u32, P.k2, lane);
            const v2i bf = exl3_bfragq(wq + m_cl * 128 + kt * 16 + 8 * hh);
            ai = exl3_mmaq(af, bf, ai);
          }
#endif
        }
        const float sc = wsc[m_cl];
        const float bias = EXL3_C0 * (float)wsum[m_cl];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += sc * (EXL3_K4 * (float)ai[i] + bias);
      }
    } else {
#if !EXL3_MUL1_ONLY
      const int ktw = 8 / NW;
      for (int kb = 0; kb < 16; ++kb) {
        exl3_stage_gu_kblock<NW, false>(X_bf16, rows, r0, cnt, suh, kb, act.q, act.f, sb_sc, sb_sum);
        __syncthreads();
#pragma unroll
        for (int dk = 0; dk < ktw; ++dk) {
          const int kt = wave * ktw + dk;
          const u32* t = w_nt + (size_t)(kb * 8 + kt) * P.w_u32;
          const v8h af = exl3_fragf_gen(t, P.w_u32, P.k2, P.cb, lane);
          const v8h bf = exl3_bfragf(act.f + m_cl * 128 + kt * 16 + 4 * hh);
          acc = exl3_mmaf(af, bf, acc);
        }
        __syncthreads();
      }
#endif
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) rbuf[wave][tok * 16 + 8 * hh + i] = acc[i];
    __syncthreads();
    if (wave == 0 && tok < cnt) {
      unsigned short* yo = Y + (size_t)(r0 + tok) * (2 * IH) + 16 * nt + 8 * hh;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float s = rbuf[0][tok * 16 + 8 * hh + i];
#pragma unroll
        for (int w = 1; w < NW; ++w) s += rbuf[w][tok * 16 + 8 * hh + i];
        yo[i] = exl3_bf16_rne(s);
      }
    }
    return;
  }

  for (int row_base = 0; row_base < cnt; row_base += 64) {
    const int cm = min(64, cnt - row_base);
    const int c_ntb = (cm + 15) >> 4;
    v8f acc = {};
    const int tb = wave;
    const bool live_w = tb < c_ntb;
    const int m_idx = live_w ? (tb * 16 + tok) : 0;
    const bool live_tok = live_w && (m_idx < cm);
    const int m_cl = live_tok ? m_idx : 0;
    for (int kb = 0; kb < 16; ++kb) {
      if (use_q8) exl3_stage_gu_kblock<NW, true>(X_bf16, rows, r0 + row_base, cm, suh, kb, act.q, nullptr, sb_sc, sb_sum);
#if !EXL3_MUL1_ONLY
      else exl3_stage_gu_kblock<NW, false>(X_bf16, rows, r0 + row_base, cm, suh, kb, act.q, act.f, sb_sc, sb_sum);
#endif
      __syncthreads();
      if (live_w) {
        if (use_q8) {
          v8i ai = {};
          if (fast_k4) {
            u64 ra0, ra1; u32 w31;
            exl3_ld_k4_buf(wrs, kb * 1024, Pk4, ra0, ra1, w31);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
              u64 na0 = 0, na1 = 0; u32 nw31 = 0;
              if (kt + 1 < 8) exl3_ld_k4_buf(wrs, kb * 1024 + (kt + 1) * 128, Pk4, na0, na1, nw31);
              const v2i af = exl3_fragq_k4_loaded(w31, ra0, ra1, Pk4);
              const v2i bf = exl3_bfragq(act.q + m_cl * 128 + kt * 16 + 8 * hh);
              ai = exl3_mmaq(af, bf, ai);
              ra0 = na0; ra1 = na1; w31 = nw31;
            }
          } else {
#if !EXL3_K4_ONLY
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
              const u32* t = w_nt + (size_t)(kb * 8 + kt) * P.w_u32;
              const v2i af = exl3_fragq_gen(t, P.w_u32, P.k2, lane);
              const v2i bf = exl3_bfragq(act.q + m_cl * 128 + kt * 16 + 8 * hh);
              ai = exl3_mmaq(af, bf, ai);
            }
#endif
          }
          const float sc = sb_sc[m_cl];
          const float bias = EXL3_C0 * (float)sb_sum[m_cl];
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] += sc * (EXL3_K4 * (float)ai[i] + bias);
        } else {
#if !EXL3_MUL1_ONLY
#pragma unroll
          for (int kt = 0; kt < 8; ++kt) {
            const u32* t = w_nt + (size_t)(kb * 8 + kt) * P.w_u32;
            const v8h af = exl3_fragf_gen(t, P.w_u32, P.k2, P.cb, lane);
            const v8h bf = exl3_bfragf(act.f + m_cl * 128 + kt * 16 + 4 * hh);
            acc = exl3_mmaf(af, bf, acc);
          }
#endif
        }
      }
      __syncthreads();
    }
    if (live_tok) {
      unsigned short* yo = Y + (size_t)(r0 + row_base + m_idx) * (2 * IH) + 16 * nt + 8 * hh;
#pragma unroll
      for (int i = 0; i < 8; ++i) yo[i] = exl3_bf16_rne(acc[i]);
    }
  }
}

// Core EXL3 down 1-n-tile GEMM (legacy / non-folded path, NW = 4 or 8).
template <int NW, int IH = 256>
__device__ __forceinline__ void exl3_dn_ntile_impl(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab,
    const int* __restrict__ rows, const signed char* __restrict__ Q,
    const float* __restrict__ QS, const int* __restrict__ SAD,
    unsigned short* __restrict__ Y, int nt, int item) {
  constexpr int KT = IH / 16;
  __shared__ float rbuf[NW][16 * 16];
  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt <= 0) return;
  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* meta = (const char*)(uintptr_t)recs[us + 2];
  const Exl3Proj P = exl3_dn_proj(meta);
  const u32* w_nt = P.tr + (size_t)nt * (size_t)KT * P.w_u32;

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int tok = lane & 15, hh = lane >> 4;
#if EXL3_K4_ONLY
  constexpr bool use_q8 = true;
  constexpr bool fast_k4 = true;
#elif EXL3_MUL1_ONLY
  constexpr bool use_q8 = true;
  const bool fast_k4 = (P.k2 == 8u);
#else
  const bool use_q8 = (P.cb == 2u);
  const bool fast_k4 = use_q8 && (P.k2 == 8u);
#endif
  const Exl3PlanK4 Pk4(lane);
  const __amdgpu_buffer_rsrc_t wrs = EXL3_RSRC(w_nt);

  const int ntb = (cnt + 15) >> 4;
  if (ntb == 1) {
    const int rr = rows[r0 + (tok < cnt ? tok : 0)];
    const signed char* qr = Q + (size_t)rr * IH + 8 * hh;
    const float sc = QS[rr];
    const int kpw = KT / NW;
    const int k0 = wave * kpw;
    v8f acc = {};
    if (use_q8) {
      v8i ai = {};
      if (fast_k4) {
        u64 ra0, ra1; u32 w31;
        exl3_ld_k4_buf(wrs, k0 * 128, Pk4, ra0, ra1, w31);
        for (int kt = 0; kt < kpw; ++kt) {
          u64 na0 = 0, na1 = 0; u32 nw31 = 0;
          if (kt + 1 < kpw) exl3_ld_k4_buf(wrs, (k0 + kt + 1) * 128, Pk4, na0, na1, nw31);
          const v2i af = exl3_fragq_k4_loaded(w31, ra0, ra1, Pk4);
          const v2i bf = exl3_bfragq(qr + (k0 + kt) * 16);
          ai = exl3_mmaq(af, bf, ai);
          ra0 = na0; ra1 = na1; w31 = nw31;
        }
      } else {
#if !EXL3_K4_ONLY
        for (int kt = k0; kt < k0 + kpw; ++kt) {
          const u32* t = w_nt + (size_t)kt * P.w_u32;
          const v2i af = exl3_fragq_gen(t, P.w_u32, P.k2, lane);
          const v2i bf = exl3_bfragq(qr + kt * 16);
          ai = exl3_mmaq(af, bf, ai);
        }
#endif
      }
      const float bias = (wave == 0) ? (EXL3_C0 * (float)SAD[rr]) : 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = sc * (EXL3_K4 * (float)ai[i] + bias);
    } else {
#if !EXL3_MUL1_ONLY
      for (int kt = k0; kt < k0 + kpw; ++kt) {
        const u32* t = w_nt + (size_t)kt * P.w_u32;
        const v8h af = exl3_fragf_gen(t, P.w_u32, P.k2, P.cb, lane);
        v8h bf;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          bf[j] = (_Float16)((float)qr[kt * 16 + j] * sc);
          bf[4 + j] = (_Float16)((float)qr[kt * 16 + 4 + j] * sc);
        }
        acc = exl3_mmaf(af, bf, acc);
      }
#endif
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) rbuf[wave][tok * 16 + 8 * hh + i] = acc[i];
    __syncthreads();
    if (wave == 0 && tok < cnt) {
      unsigned short* yo = Y + (size_t)(r0 + tok) * 2048 + 16 * nt + 8 * hh;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float s = rbuf[0][tok * 16 + 8 * hh + i];
#pragma unroll
        for (int w = 1; w < NW; ++w) s += rbuf[w][tok * 16 + 8 * hh + i];
        yo[i] = exl3_bf16_rne(s);
      }
    }
    return;
  }

  for (int tb = wave; tb < ntb; tb += NW) {
    const int m_idx = tb * 16 + tok;
    const bool live_tok = m_idx < cnt;
    const int rr = rows[r0 + (live_tok ? m_idx : 0)];
    const signed char* qr = Q + (size_t)rr * IH + 8 * hh;
    const float sc = QS[rr];
    v8f acc = {};
    if (use_q8) {
      v8i ai = {};
      if (fast_k4) {
        u64 ra0, ra1; u32 w31;
        exl3_ld_k4_buf(wrs, 0, Pk4, ra0, ra1, w31);
#pragma unroll 2
        for (int kt = 0; kt < KT; ++kt) {
          u64 na0 = 0, na1 = 0; u32 nw31 = 0;
          if (kt + 1 < KT) exl3_ld_k4_buf(wrs, (kt + 1) * 128, Pk4, na0, na1, nw31);
          const v2i af = exl3_fragq_k4_loaded(w31, ra0, ra1, Pk4);
          const v2i bf = exl3_bfragq(qr + kt * 16);
          ai = exl3_mmaq(af, bf, ai);
          ra0 = na0; ra1 = na1; w31 = nw31;
        }
      } else {
#if !EXL3_K4_ONLY
        for (int kt = 0; kt < KT; ++kt) {
          const u32* t = w_nt + (size_t)kt * P.w_u32;
          const v2i af = exl3_fragq_gen(t, P.w_u32, P.k2, lane);
          const v2i bf = exl3_bfragq(qr + kt * 16);
          ai = exl3_mmaq(af, bf, ai);
        }
#endif
      }
      const float bias = EXL3_C0 * (float)SAD[rr];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = sc * (EXL3_K4 * (float)ai[i] + bias);
    } else {
#if !EXL3_MUL1_ONLY
      for (int kt = 0; kt < KT; ++kt) {
        const u32* t = w_nt + (size_t)kt * P.w_u32;
        const v8h af = exl3_fragf_gen(t, P.w_u32, P.k2, P.cb, lane);
        v8h bf;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          bf[j] = (_Float16)((float)qr[kt * 16 + j] * sc);
          bf[4 + j] = (_Float16)((float)qr[kt * 16 + 4 + j] * sc);
        }
        acc = exl3_mmaf(af, bf, acc);
      }
#endif
    }
    if (live_tok) {
      unsigned short* yo = Y + (size_t)(r0 + m_idx) * 2048 + 16 * nt + 8 * hh;
#pragma unroll
      for (int i = 0; i < 8; ++i) yo[i] = exl3_bf16_rne(acc[i]);
    }
  }
}
'''

EXL3_MOE_ENTRYPOINTS = r'''
// ---- Exported tqd4-ABI entrypoints ----
extern "C" __global__ __launch_bounds__(128) void tqd4_gu_m16_nw4(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<4>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_gu_m16_nw8(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<8>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_gu_m32_nw4(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<4>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_gu_m32_nw8(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<8>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_gu_pf_nw4(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<4>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_gu_pf_nw8(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<8>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_dn_m16_nw4(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<4>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_dn_m16_nw8(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<8>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_dn_m32_nw4(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<4>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_dn_m32_nw8(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<8>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_dn_pf_nw4(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<4>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_dn_pf_nw8(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<8>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
// TP=1 (IH=512: N_gu=1024, K_dn=512) routed-expert entrypoints (leaves all TP=2 symbols untouched).
extern "C" __global__ __launch_bounds__(128) void tqd4_gu_m16_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<4, 512>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_gu_m16_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<8, 512>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_gu_m32_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<4, 512>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_gu_m32_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<8, 512>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_gu_pf_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<4, 512>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_gu_pf_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<8, 512>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_dn_m16_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<4, 512>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_dn_m16_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<8, 512>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_dn_m32_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<4, 512>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_dn_m32_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<8, 512>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_dn_pf_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<4, 512>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_dn_pf_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  exl3_dn_ntile_impl<8, 512>(recs, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}

// Builds `tab` and `dnrows` only (EXL3 fuses `had128(bi * suh)` directly inside gate_up).
extern "C" __global__ __launch_bounds__(256) void tqd4_tok_t256(
    const unsigned short* __restrict__ x, const u32* __restrict__ sig, signed char* __restrict__ X,
    float* __restrict__ sx, int* __restrict__ sa, const int* __restrict__ meta, const int* __restrict__ te,
    const int* __restrict__ t0, const int* __restrict__ tr, int* __restrict__ tab, int* __restrict__ dnrows,
    int tc, int pcap, int e_shared) {
  (void)x; (void)sig; (void)X; (void)sx; (void)sa;
  if (blockIdx.x != 0) return;
  const int tid = threadIdx.x;
  const int nt = meta[0];
  for (int t = tid; t < tc; t += 256) {
    const int e = te[t];
    const bool live = t < nt && e != e_shared;
    tab[3 * t] = live ? 3 * e : 0;
    tab[3 * t + 1] = live ? tr[t] : 0;
    tab[3 * t + 2] = live ? t0[t] : 0;
  }
  for (int c = tid; c < pcap; c += 256) dnrows[c] = c;
}

extern "C" __global__ __launch_bounds__(256) void tqd4_silu_t256(
    const unsigned short* __restrict__ G, const unsigned long long* __restrict__ xdn, const int* __restrict__ te,
    const int* __restrict__ t0, const int* __restrict__ tr, const int* __restrict__ meta, signed char* __restrict__ Q,
    float* __restrict__ sc, int* __restrict__ sa, int rank, int e_shared) {
  (void)rank;
  const int tile = blockIdx.x;
  if (tile >= meta[0]) return;
  const int e = te[tile];
  if (e == e_shared) return;
  const int row0 = t0[tile], M = tr[tile];
  const _Float16* __restrict__ aux = (const _Float16*)(uintptr_t)xdn[3 * (size_t)e + 2];
  const Exl3SiluAux<256> A(aux, threadIdx.x & 31);
  for (int m = threadIdx.x >> 5; m < M; m += 8) exl3_silu_row_wave_aux<256>(row0 + m, G, A, Q, sc, sa);
}

extern "C" __global__ __launch_bounds__(256) void tqd4_epi_t256(
    unsigned short* __restrict__ Y, const unsigned long long* __restrict__ xdn, const int* __restrict__ te,
    const int* __restrict__ t0, const int* __restrict__ tr, const int* __restrict__ meta, int e_shared) {
  const int tile = blockIdx.x;
  if (tile >= meta[0]) return;
  const int e = te[tile];
  if (e == e_shared) return;
  const int row0 = t0[tile], M = tr[tile];
  const _Float16* __restrict__ svd = (const _Float16*)(uintptr_t)xdn[3 * (size_t)e + 1];
  for (int m = threadIdx.x >> 5; m < M; m += 8) exl3_epi_row_wave(Y + (size_t)(row0 + m) * 2048, svd);
}
'''

EXL3_BACK_TAIL = EXL3_COMMON + r'''
// ================================================================ EXL3 fused back-half routed bodies
// Decode/tree-verify gate_up (`M <= 16`) for GUT in {8, 4} (IH=256) or {16, 8} (IH=512) with
// bank-conflict-free 136-B double-buffered LDS and 2-deep EXL3_RSRC buffer prefetch.
template <int GUT, int IH = 256, typename WaitF>
__device__ __forceinline__ void exl3_back_gu(
    const unsigned long long* __restrict__ xgu, const int* __restrict__ row_tok,
    const unsigned short* __restrict__ bi, unsigned short* __restrict__ GU,
    int j, int slot, int M, int row0, signed char* sh_buf, float* sb_sc, int* sb_sum, WaitF&& wait) {
  constexpr int QSTR = 136;
  constexpr int N_NT = IH / 16;
  constexpr int NT_WG = (2 * N_NT) / GUT;
  constexpr bool SPLIT_K = (NT_WG == 4);
  _Float16* sh_f16 = reinterpret_cast<_Float16*>(sh_buf);
  float* rbuf = reinterpret_cast<float*>(sh_buf);

  wait();
  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* rec0 = (const char*)(uintptr_t)xgu[us];
  const _Float16* suh_all = (const _Float16*)(uintptr_t)xgu[us + 1];
  const char* meta = (const char*)(uintptr_t)xgu[us + 2];

  const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
  const int tok = lane & 15, hh = lane >> 4;
  const int m_cl = tok < M ? tok : 0;

  const int nt0 = j * NT_WG;
  const bool is_up = nt0 >= N_NT;
  const int nt_l = (is_up ? (nt0 - N_NT) : nt0) + (SPLIT_K ? (wave >> 1) : wave);
  const int kw = SPLIT_K ? (wave & 1) : 0;
  const Exl3Proj P = exl3_gu_proj(rec0, meta, is_up);
  const _Float16* suh = is_up ? (suh_all + 2048) : suh_all;
  const u32* w_nt = P.tr + (size_t)nt_l * 128u * P.w_u32;
#if EXL3_K4_ONLY
  constexpr bool use_q8 = true;
  constexpr bool fast_k4 = true;
#elif EXL3_MUL1_ONLY
  constexpr bool use_q8 = true;
  const bool fast_k4 = (P.k2 == 8u);
#else
  const bool use_q8 = (P.cb == 2u);
  const bool fast_k4 = use_q8 && (P.k2 == 8u);
#endif
  const Exl3PlanK4 Pk4(lane);
  const __amdgpu_buffer_rsrc_t wrs = EXL3_RSRC(w_nt);
  v8f acc = {};

  if (use_q8) {
    exl3_stage_gu_kblock<8, true, QSTR>(bi, row_tok, row0, M, suh, 0, sh_buf, sh_f16, sb_sc, sb_sum);
    __syncthreads();
    for (int kb = 0; kb < 16; ++kb) {
      const int cur = kb & 1;
      const int nxt = cur ^ 1;
      signed char* cur_q = sh_buf + cur * (16 * QSTR);
      float* cur_sc = sb_sc + cur * 16;
      int* cur_sum = sb_sum + cur * 16;
      if ((!SPLIT_K) || ((kb & 1) == kw)) {
        v8i ai = {};
        if (fast_k4) {
          u64 ra0, ra1; u32 w31;
          exl3_ld_k4_buf(wrs, kb * 1024, Pk4, ra0, ra1, w31);
#pragma unroll
          for (int kt = 0; kt < 8; ++kt) {
            u64 na0 = 0, na1 = 0; u32 nw31 = 0;
            if (kt + 1 < 8) exl3_ld_k4_buf(wrs, kb * 1024 + (kt + 1) * 128, Pk4, na0, na1, nw31);
            const v2i af = exl3_fragq_k4_loaded(w31, ra0, ra1, Pk4);
            const v2i bf = exl3_bfragq(cur_q + m_cl * QSTR + kt * 16 + 8 * hh);
            ai = exl3_mmaq(af, bf, ai);
            ra0 = na0; ra1 = na1; w31 = nw31;
          }
        } else {
#if !EXL3_K4_ONLY
#pragma unroll
          for (int kt = 0; kt < 8; ++kt) {
            const u32* t = w_nt + (size_t)(kb * 8 + kt) * P.w_u32;
            const v2i af = exl3_fragq_gen(t, P.w_u32, P.k2, lane);
            const v2i bf = exl3_bfragq(cur_q + m_cl * QSTR + kt * 16 + 8 * hh);
            ai = exl3_mmaq(af, bf, ai);
          }
#endif
        }
        const float sc = cur_sc[m_cl];
        const float bias = EXL3_C0 * (float)cur_sum[m_cl];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += sc * (EXL3_K4 * (float)ai[i] + bias);
      }
      if (kb + 1 < 16) {
        exl3_stage_gu_kblock<8, true, QSTR>(
            bi, row_tok, row0, M, suh, kb + 1, sh_buf + nxt * (16 * QSTR), sh_f16, sb_sc + nxt * 16, sb_sum + nxt * 16);
      }
      __syncthreads();
    }
  } else {
#if !EXL3_MUL1_ONLY
    for (int kb = 0; kb < 16; ++kb) {
      exl3_stage_gu_kblock<8, false>(bi, row_tok, row0, M, suh, kb, sh_buf, sh_f16, sb_sc, sb_sum);
      __syncthreads();
      if ((!SPLIT_K) || ((kb & 1) == kw)) {
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          const u32* t = w_nt + (size_t)(kb * 8 + kt) * P.w_u32;
          const v8h af = exl3_fragf_gen(t, P.w_u32, P.k2, P.cb, lane);
          const v8h bf = exl3_bfragf(sh_f16 + m_cl * 128 + kt * 16 + 4 * hh);
          acc = exl3_mmaf(af, bf, acc);
        }
      }
      __syncthreads();
    }
#endif
  }

  if constexpr (SPLIT_K) {
#pragma unroll
    for (int i = 0; i < 8; ++i) rbuf[wave * 256 + tok * 16 + 8 * hh + i] = acc[i];
    __syncthreads();
    if (kw == 0 && tok < M) {
      const int nt = nt0 + (wave >> 1);
      u32 pk[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float v0 = rbuf[wave * 256 + tok * 16 + 8 * hh + 2 * i] + rbuf[(wave + 1) * 256 + tok * 16 + 8 * hh + 2 * i];
        const float v1 = rbuf[wave * 256 + tok * 16 + 8 * hh + 2 * i + 1] + rbuf[(wave + 1) * 256 + tok * 16 + 8 * hh + 2 * i + 1];
        pk[i] = (u32)exl3_bf16_rne(v0) | ((u32)exl3_bf16_rne(v1) << 16);
      }
      *reinterpret_cast<uint4*>(GU + (size_t)(row0 + tok) * (2 * IH) + 16 * nt + 8 * hh) =
          make_uint4(pk[0], pk[1], pk[2], pk[3]);
    }
  } else {
    if (tok < M) {
      const int nt = nt0 + wave;
      u32 pk[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        pk[i] = (u32)exl3_bf16_rne(acc[2 * i]) | ((u32)exl3_bf16_rne(acc[2 * i + 1]) << 16);
      *reinterpret_cast<uint4*>(GU + (size_t)(row0 + tok) * (2 * IH) + 16 * nt + 8 * hh) =
          make_uint4(pk[0], pk[1], pk[2], pk[3]);
    }
  }
}

// Decode/tree-verify gate_up (`M <= 16`) for 16 n-tiles/WG (2 n-tiles/wave):
//   - IH=256 (GUT=2): j=0 owns gate[0..15], j=1 owns up[0..15]
//   - IH=512 (GUT=4): j=0,1 own gate[0..15],[16..31], j=2,3 own up[0..15],[16..31]
template <int IH = 256, typename WaitF>
__device__ __forceinline__ void exl3_back_gu2(
    const unsigned long long* __restrict__ xgu, const int* __restrict__ row_tok,
    const unsigned short* __restrict__ bi, unsigned short* __restrict__ GU,
    int j, int slot, int M, int row0, signed char* sh_buf, float* sb_sc, int* sb_sum, WaitF&& wait) {
  constexpr int QSTR = 136;
  _Float16* sh_f16 = reinterpret_cast<_Float16*>(sh_buf);

  wait();
  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* rec0 = (const char*)(uintptr_t)xgu[us];
  const _Float16* suh_all = (const _Float16*)(uintptr_t)xgu[us + 1];
  const char* meta = (const char*)(uintptr_t)xgu[us + 2];

  const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
  const int tok = lane & 15, hh = lane >> 4;
  const int m_cl = tok < M ? tok : 0;

  const bool is_up = (IH == 512) ? (j >= 2) : (j != 0);
  const int nt_proj_base = (IH == 512) ? ((j & 1) * 16) : 0;
  const int nt0 = nt_proj_base + 2 * wave;
  const int nt1 = nt0 + 1;
  const Exl3Proj P = exl3_gu_proj(rec0, meta, is_up);
  const _Float16* suh = is_up ? (suh_all + 2048) : suh_all;
  const u32* w0 = P.tr + (size_t)nt0 * 128u * P.w_u32;
  const u32* w1 = P.tr + (size_t)nt1 * 128u * P.w_u32;
#if EXL3_K4_ONLY
  constexpr bool use_q8 = true;
  constexpr bool fast_k4 = true;
#elif EXL3_MUL1_ONLY
  constexpr bool use_q8 = true;
  const bool fast_k4 = (P.k2 == 8u);
#else
  const bool use_q8 = (P.cb == 2u);
  const bool fast_k4 = use_q8 && (P.k2 == 8u);
#endif
  const Exl3PlanK4 Pk4(lane);
  const __amdgpu_buffer_rsrc_t wrs0 = EXL3_RSRC(w0);
  const __amdgpu_buffer_rsrc_t wrs1 = EXL3_RSRC(w1);
  v8f acc0 = {}, acc1 = {};

  if (use_q8) {
    exl3_stage_gu_kblock<8, true, QSTR>(bi, row_tok, row0, M, suh, 0, sh_buf, sh_f16, sb_sc, sb_sum);
    __syncthreads();
#pragma unroll 1
    for (int kb = 0; kb < 16; ++kb) {
      const int cur = kb & 1;
      const int nxt = cur ^ 1;
      const signed char* cur_q = sh_buf + cur * (16 * QSTR) + m_cl * QSTR + 8 * hh;
      const float sc = sb_sc[cur * 16 + m_cl];
      const float bias = EXL3_C0 * (float)sb_sum[cur * 16 + m_cl];
      v8i ai0 = {}, ai1 = {};
      if (fast_k4) {
        u64 a0_0, a0_1, a1_0, a1_1; u32 w31_0, w31_1;
        exl3_ld_k4_buf(wrs0, kb * 1024, Pk4, a0_0, a0_1, w31_0);
        exl3_ld_k4_buf(wrs1, kb * 1024, Pk4, a1_0, a1_1, w31_1);
#pragma unroll 2
        for (int kt = 0; kt < 8; ++kt) {
          u64 na0_0 = 0, na0_1 = 0, na1_0 = 0, na1_1 = 0; u32 nw31_0 = 0, nw31_1 = 0;
          if (kt + 1 < 8) {
            const int soff = kb * 1024 + (kt + 1) * 128;
            exl3_ld_k4_buf(wrs0, soff, Pk4, na0_0, na0_1, nw31_0);
            exl3_ld_k4_buf(wrs1, soff, Pk4, na1_0, na1_1, nw31_1);
          }
          const v2i bf = exl3_bfragq(cur_q + kt * 16);
          ai0 = exl3_mmaq(exl3_fragq_k4_loaded(w31_0, a0_0, a0_1, Pk4), bf, ai0);
          ai1 = exl3_mmaq(exl3_fragq_k4_loaded(w31_1, a1_0, a1_1, Pk4), bf, ai1);
          a0_0 = na0_0; a0_1 = na0_1; w31_0 = nw31_0;
          a1_0 = na1_0; a1_1 = na1_1; w31_1 = nw31_1;
        }
      } else {
#if !EXL3_K4_ONLY
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {
          const v2i bf = exl3_bfragq(cur_q + kt * 16);
          ai0 = exl3_mmaq(exl3_fragq_gen(w0 + (size_t)(kb * 8 + kt) * P.w_u32, P.w_u32, P.k2, lane), bf, ai0);
          ai1 = exl3_mmaq(exl3_fragq_gen(w1 + (size_t)(kb * 8 + kt) * P.w_u32, P.w_u32, P.k2, lane), bf, ai1);
        }
#endif
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc0[i] += sc * (EXL3_K4 * (float)ai0[i] + bias);
        acc1[i] += sc * (EXL3_K4 * (float)ai1[i] + bias);
      }
      if (kb + 1 < 16) {
        exl3_stage_gu_kblock<8, true, QSTR>(
            bi, row_tok, row0, M, suh, kb + 1, sh_buf + nxt * (16 * QSTR), sh_f16, sb_sc + nxt * 16, sb_sum + nxt * 16);
      }
      __syncthreads();
    }
  } else {
#if !EXL3_MUL1_ONLY
    for (int kb = 0; kb < 16; ++kb) {
      exl3_stage_gu_kblock<8, false>(bi, row_tok, row0, M, suh, kb, sh_buf, sh_f16, sb_sc, sb_sum);
      __syncthreads();
#pragma unroll 1
      for (int kt = 0; kt < 8; ++kt) {
        const v8h bf = exl3_bfragf(sh_f16 + m_cl * 128 + kt * 16 + 4 * hh);
        acc0 = exl3_mmaf(exl3_fragf_gen(w0 + (size_t)(kb * 8 + kt) * P.w_u32, P.w_u32, P.k2, P.cb, lane), bf, acc0);
        acc1 = exl3_mmaf(exl3_fragf_gen(w1 + (size_t)(kb * 8 + kt) * P.w_u32, P.w_u32, P.k2, P.cb, lane), bf, acc1);
      }
      __syncthreads();
    }
#endif
  }

  if (tok < M) {
    const int base_nt = (IH == 512) ? (j * 16) : (is_up ? 16 : 0);
    unsigned short* y0 = GU + (size_t)(row0 + tok) * (2 * IH) + 16 * (base_nt + 2 * wave) + 8 * hh;
    u32 pk0[4], pk1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      pk0[i] = (u32)exl3_bf16_rne(acc0[2 * i]) | ((u32)exl3_bf16_rne(acc0[2 * i + 1]) << 16);
      pk1[i] = (u32)exl3_bf16_rne(acc1[2 * i]) | ((u32)exl3_bf16_rne(acc1[2 * i + 1]) << 16);
    }
    *reinterpret_cast<uint4*>(y0) = make_uint4(pk0[0], pk0[1], pk0[2], pk0[3]);
    *reinterpret_cast<uint4*>(y0 + 16) = make_uint4(pk1[0], pk1[1], pk1[2], pk1[3]);
  }
}

// Decode/tree-verify down + fused `had128 * down.svh` epilogue for one 128-col output block `nb` (0..15).
// Coalesced 1-uint4/thread LDS staging of `Q` (`sQ[16 * 272]`, 4.35 KiB per 256-col K-half) + BF16 LDS
// epilogue (`L16[16 * 136]`, 4.35 KiB) reusing the shared 8 KiB `sh_exl3` buffer + 2-deep `EXL3_RSRC` prefetch.
template <int IH = 256, typename WaitF>
__device__ __forceinline__ void exl3_back_dn_epi(
    const unsigned long long* __restrict__ xgu, const unsigned long long* __restrict__ xdn,
    const signed char* __restrict__ Q, const float* __restrict__ QS, const int* __restrict__ SAD,
    unsigned short* __restrict__ Y, int nb, int slot, int M, int row0, signed char* sh_buf, WaitF&& wait) {
  constexpr int KT = IH / 16;
  constexpr int NKH = IH / 256;
  constexpr int SQ_STR = 272;
  constexpr int L16_STR = 136;
  wait();
  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* meta = (const char*)(uintptr_t)xgu[us + 2];
  const _Float16* svd = (const _Float16*)(uintptr_t)xdn[us + 1] + nb * 128;
  const Exl3Proj P = exl3_dn_proj(meta);

  const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
  const int tok = lane & 15, hh = lane >> 4;
  const int nt = nb * 8 + wave;
  const u32* w_nt = P.tr + (size_t)nt * (size_t)KT * P.w_u32;
#if EXL3_K4_ONLY
  constexpr bool use_q8 = true;
  constexpr bool fast_k4 = true;
#elif EXL3_MUL1_ONLY
  constexpr bool use_q8 = true;
  const bool fast_k4 = (P.k2 == 8u);
#else
  const bool use_q8 = (P.cb == 2u);
  const bool fast_k4 = use_q8 && (P.k2 == 8u);
#endif
  const Exl3PlanK4 Pk4(lane);
  const __amdgpu_buffer_rsrc_t wrs = EXL3_RSRC(w_nt);

  const int lr = tid >> 4, lc = (tid & 15) * 16;
  const int m_cl = tok < M ? tok : 0;
  const int rr = row0 + m_cl;
  const signed char* qr = sh_buf + m_cl * SQ_STR + 8 * hh;
  const float sc = QS[rr];
  v8f acc = {};
  if (use_q8) {
    v8i ai = {};
#pragma unroll 1
    for (int kh = 0; kh < NKH; ++kh) {
      // Coalesced 1-uint4/thread load of all M <= 16 rows x 256 B of Q into LDS (8x wave reuse!)
      if (lr < M) {
        *reinterpret_cast<uint4*>(sh_buf + lr * SQ_STR + lc) =
            *reinterpret_cast<const uint4*>(Q + (size_t)(row0 + lr) * IH + kh * 256 + lc);
      }
      __syncthreads();
      if (fast_k4) {
        const int kbase_b = kh * 16 * 128;
        u64 ra0, ra1; u32 w31;
        exl3_ld_k4_buf(wrs, kbase_b, Pk4, ra0, ra1, w31);
#pragma unroll 2
        for (int kt = 0; kt < 16; ++kt) {
          u64 na0 = 0, na1 = 0; u32 nw31 = 0;
          if (kt + 1 < 16) exl3_ld_k4_buf(wrs, kbase_b + (kt + 1) * 128, Pk4, na0, na1, nw31);
          const v2i af = exl3_fragq_k4_loaded(w31, ra0, ra1, Pk4);
          const v2i bf = exl3_bfragq(qr + kt * 16);
          ai = exl3_mmaq(af, bf, ai);
          ra0 = na0; ra1 = na1; w31 = nw31;
        }
      } else {
#if !EXL3_K4_ONLY
        for (int kt = 0; kt < 16; ++kt) {
          const u32* t = w_nt + (size_t)(kh * 16 + kt) * P.w_u32;
          const v2i af = exl3_fragq_gen(t, P.w_u32, P.k2, lane);
          const v2i bf = exl3_bfragq(qr + kt * 16);
          ai = exl3_mmaq(af, bf, ai);
        }
#endif
      }
      __syncthreads();  // all waves done reading sQ before next K-half or reusing sh_buf as L16!
    }
    const float bias = EXL3_C0 * (float)SAD[rr];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = sc * (EXL3_K4 * (float)ai[i] + bias);
  } else {
#if !EXL3_MUL1_ONLY
#pragma unroll
    for (int kh = 0; kh < NKH; ++kh) {
      if (lr < M) {
        *reinterpret_cast<uint4*>(sh_buf + lr * SQ_STR + lc) =
            *reinterpret_cast<const uint4*>(Q + (size_t)(row0 + lr) * IH + kh * 256 + lc);
      }
      __syncthreads();
      for (int kt = 0; kt < 16; ++kt) {
        const u32* t = w_nt + (size_t)(kh * 16 + kt) * P.w_u32;
        const v8h af = exl3_fragf_gen(t, P.w_u32, P.k2, P.cb, lane);
        v8h bf;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          bf[j] = (_Float16)((float)qr[kt * 16 + j] * sc);
          bf[4 + j] = (_Float16)((float)qr[kt * 16 + 4 + j] * sc);
        }
        acc = exl3_mmaf(af, bf, acc);
      }
      __syncthreads();
    }
#endif
  }

  unsigned short* L16 = reinterpret_cast<unsigned short*>(sh_buf);
  if (tok < M) {
    u32 pk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      pk[i] = (u32)exl3_bf16_rne(acc[2 * i]) | ((u32)exl3_bf16_rne(acc[2 * i + 1]) << 16);
    *reinterpret_cast<uint4*>(L16 + tok * L16_STR + wave * 16 + 8 * hh) =
        make_uint4(pk[0], pk[1], pk[2], pk[3]);
  }
  __syncthreads();

  const int hw_id = tid >> 4, hl = tid & 15;
  if (hw_id < M) {
    float sv[8];
    exl3_ld_f16x8(svd + 8 * hl, sv);
    const uint4 r4 = *reinterpret_cast<const uint4*>(L16 + hw_id * L16_STR + 8 * hl);
    const u32 rw[4] = {r4.x, r4.y, r4.z, r4.w};
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[2 * j] = exl3_bf16f((unsigned short)(rw[j] & 0xFFFFu));
      v[2 * j + 1] = exl3_bf16f((unsigned short)(rw[j] >> 16));
    }
    exl3_had128_unscaled_hw16(v, hl);
    u32 w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      w[j] = (u32)exl3_bf16_rne(v[2 * j] * (EXL3_RS * sv[2 * j])) |
             ((u32)exl3_bf16_rne(v[2 * j + 1] * (EXL3_RS * sv[2 * j + 1])) << 16);
    *reinterpret_cast<uint4*>(Y + (size_t)(row0 + hw_id) * 2048 + nb * 128 + 8 * hl) =
        make_uint4(w[0], w[1], w[2], w[3]);
  }
}

// ================================================================ EXL3 ticket-ordered fused back half
template <int FMODE, int IH = 256>
__device__ __forceinline__ void exl3_back_impl(
    signed char *__restrict__ A, float *__restrict__ As,
    const unsigned long long *__restrict__ xgu, const unsigned long long *__restrict__ xdn,
    const int *__restrict__ tile_expert, const int *__restrict__ tile_row0,
    const int *__restrict__ tile_rows, const int *__restrict__ row_tok,
    const int *__restrict__ meta, int *__restrict__ Pgu, int *__restrict__ Pdn,
    int *__restrict__ cgu, int *__restrict__ cdn, __bf16 *__restrict__ GU,
    signed char *__restrict__ Q, float *__restrict__ QS, __bf16 *__restrict__ Y,
    const float *__restrict__ topk_w, const int *__restrict__ route_pos,
    const __bf16 *__restrict__ wsg, const __bf16 *__restrict__ bi, __bf16 *__restrict__ sg,
    __bf16 *__restrict__ out, int *__restrict__ sync, const int T, const int Pmax,
    const int tc, const float *__restrict__ tsh, const u32 *__restrict__ tqs, signed char *__restrict__ XT,
    float *__restrict__ XS, int *__restrict__ XA, int *__restrict__ SAD, const int e_sh, const int rank,
    const FarArgs fa) {
  (void)tqs; (void)XT; (void)XS; (void)XA; (void)rank;
  constexpr int NBG = 2 * IH / 128, NBD = 2048 / 128, K = 2048;
  __shared__ int s_v, s_f0, s_f1, s_sl;
  // Shared 8 KiB LDS: 2x2.1 KiB bank-conflict-free q8 act (or 8 KiB rbuf, or 4.35 KiB sQ / L16).
  __shared__ __attribute__((aligned(16))) signed char sh_exl3[8192];
  __shared__ float sb_sc[32];
  __shared__ int sb_sum[32];
  const int tid = threadIdx.x;
  int *const tk = sync, *const sgf = sync + 1, *const cdone = sync + 2, *const nbc = sync + 3;
  int *const gdone = sync + 3 + NBD, *const sready = gdone + tc, *const ddone = sready + tc;
  int *const tokc = ddone + tc;
  unsigned short *const GU16 = reinterpret_cast<unsigned short *>(GU);
  unsigned short *const Y16 = reinterpret_cast<unsigned short *>(Y);
  const unsigned short *const BI16 = reinterpret_cast<const unsigned short *>(bi);
  if (tid == 0) {
    const int v = atomicAdd(tk, 1);
    if (v == (int)gridDim.x - 1) *tk = 0;
    s_v = v;
  }
  __syncthreads();
  const int v = __builtin_amdgcn_readfirstlane(s_v);
  const int ntile = meta[0];
  if (v == 0) {
    moe_x_bgemm_sk_body<16>(wsg, bi, nullptr, nullptr, sg, 1, T, 2048, 0, 0, 0, 1, 1, &s_sl, mx_nobar{});
    __syncthreads();
    __threadfence();
    unsigned fs = 0;
    if constexpr (FMODE >= 0) fs = far_call_begin(fa);
    if (ntile == 0) {
      if (tid == 0) {
        const int want = T | (T << 16);
        while (__hip_atomic_load(tokc, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != want)
          __builtin_amdgcn_s_sleep(2);
        *tokc = 0;
      }
      __syncthreads();
      for (int nb = 0; nb < NBD; ++nb) {
        mx_combine_slice(nb, T, Y, topk_w, route_pos, sg, meta, out);
        if constexpr (FMODE >= 0) far_exchange<FMODE>(nb, T, out, fa, fs);
      }
      return;
    }
    if (tid == 0) __hip_atomic_store(sgf, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    return;
  }
  int u = v - 1;
  if (u < 2 * T) {
    if (u < T) {
      m7_tok_row(bi, tsh, A, As, K, u);
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        atomicAdd(tokc, 1);
      }
    } else if (tid == 0) {
      atomicAdd(tokc, 1 << 16);
    }
    return;
  }
  u -= 2 * T;
  const int GUT = __builtin_amdgcn_readfirstlane(((int)gridDim.x - 1 - 2 * T) / (tc > 0 ? tc : 1) - 16);
  const int NGU = tc * GUT;
  if (u < NGU) {
    const int tile = u / GUT, j = u - tile * GUT;
    if (tile >= ntile) return;
    const int e = tile_expert[tile];
    const bool shr = e == e_sh;
    if (shr && GUT >= NBG && j >= NBG) return;
    auto wait_tok = [&]() {
      if (shr) {
        if (tid == 0)
          while ((__hip_atomic_load(tokc, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & 0xFFFF) < T)
            __builtin_amdgcn_s_sleep(2);
        __syncthreads();
        __threadfence();
      }
    };
    const int row0 = tile_row0[tile], M = tile_rows[tile];
    if (shr) {
      if (GUT * 2 == NBG) {
        m7_i4_impl<8, 1, 1, true, true, false>(A, xgu, tile_expert, tile_row0, tile_rows, row_tok, meta, As, Pgu,
                                               cgu, GU, 2 * IH, K, Pmax, 2 * j, tile, 0, NBG, wait_tok);
        __syncthreads();
        m7_i4_impl<8, 1, 1, true, true, false>(A, xgu, tile_expert, tile_row0, tile_rows, row_tok, meta, As, Pgu,
                                               cgu, GU, 2 * IH, K, Pmax, 2 * j + 1, tile, 0, NBG, mx_nowait{});
      } else {
        m7_i4_impl<8, 1, 1, true, true, false>(A, xgu, tile_expert, tile_row0, tile_rows, row_tok, meta, As, Pgu,
                                               cgu, GU, 2 * IH, K, Pmax, j, tile, 0, NBG, wait_tok);
      }
    } else if constexpr (IH == 256) {
      if (GUT == 8) {
        exl3_back_gu<8, 256>(xgu, row_tok, BI16, GU16, j, 3 * e, M, row0, sh_exl3, sb_sc, sb_sum, mx_nowait{});
      } else if (GUT == 4) {
        exl3_back_gu<4, 256>(xgu, row_tok, BI16, GU16, j, 3 * e, M, row0, sh_exl3, sb_sc, sb_sum, mx_nowait{});
      } else {
        exl3_back_gu2<256>(xgu, row_tok, BI16, GU16, j, 3 * e, M, row0, sh_exl3, sb_sc, sb_sum, mx_nowait{});
      }
    } else {
      if (GUT == 16) {
        exl3_back_gu<16, 512>(xgu, row_tok, BI16, GU16, j, 3 * e, M, row0, sh_exl3, sb_sc, sb_sum, mx_nowait{});
      } else if (GUT == 8) {
        exl3_back_gu<8, 512>(xgu, row_tok, BI16, GU16, j, 3 * e, M, row0, sh_exl3, sb_sc, sb_sum, mx_nowait{});
      } else {
        exl3_back_gu2<512>(xgu, row_tok, BI16, GU16, j, 3 * e, M, row0, sh_exl3, sb_sc, sb_sum, mx_nowait{});
      }
    }
    __syncthreads();
    const int want_g = (shr && GUT >= NBG) ? NBG : GUT;
    if (tid == 0) {
      __threadfence();
      s_f0 = atomicAdd(&gdone[tile], 1) == want_g - 1;
    }
    __syncthreads();
    if (!s_f0) return;
    __threadfence();
    if (tid == 0) gdone[tile] = 0;
    if (shr) {
      const float *__restrict__ tdn = (const float *)(uintptr_t)xdn[3 * (size_t)e + 2];
      for (int m = tid >> 5; m < M; m += 8) m7_silu_row_wave(row0 + m, GU, tdn, Q, QS, IH);
    } else {
      const _Float16 *__restrict__ aux = (const _Float16 *)(uintptr_t)xdn[3 * (size_t)e + 2];
      for (int m = tid >> 5; m < M; m += 8) exl3_silu_row_wave<IH>(row0 + m, GU16, aux, Q, QS, SAD);
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      __hip_atomic_store(&sready[tile], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    return;
  }
  u -= NGU;
  const int tile = u / NBD, nb = u - tile * NBD;
  if (tile >= ntile) return;
  auto wait_silu = [&]() {
    if (tid == 0)
      while (__hip_atomic_load(&sready[tile], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0)
        __builtin_amdgcn_s_sleep(2);
    __syncthreads();
    __threadfence();
  };
  const int e = tile_expert[tile];
  if (e == e_sh) {
    m7_i4_impl<4, 1, 1, false, true, false>(Q, xdn, tile_expert, tile_row0, tile_rows, row_tok, meta, QS, Pdn, cdn,
                                            Y, 2048, IH, Pmax, nb, tile, 0, NBD, wait_silu);
  } else {
    const int row0 = tile_row0[tile], M = tile_rows[tile];
    exl3_back_dn_epi<IH>(xgu, xdn, Q, QS, SAD, Y16, nb, 3 * e, M, row0, sh_exl3, wait_silu);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    s_f0 = atomicAdd(&ddone[tile], 1) == NBD - 1;
    s_f1 = atomicAdd(&nbc[nb], 1) == ntile - 1;
    if (s_f0) {
      sready[tile] = 0;
      ddone[tile] = 0;
    }
  }
  __syncthreads();
  if (!s_f1) return;
  __threadfence();
  if (tid == 0) {
    nbc[nb] = 0;
    while (__hip_atomic_load(sgf, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0)
      __builtin_amdgcn_s_sleep(2);
  }
  __syncthreads();
  __threadfence();
  mx_combine_slice(nb, T, Y, topk_w, route_pos, sg, meta, out);
  if constexpr (FMODE >= 0) far_exchange<FMODE>(nb, T, out, fa, far_call_read(fa));
  if (tid == 0 && atomicAdd(cdone, 1) == NBD - 1) {
    *cdone = 0;
    *tokc = 0;
    __hip_atomic_store(sgf, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

// ================================================================ High-throughput 1-WG-per-projection Prefill Kernels
// 16-n-tile (256-col) 512-thread (16-wave, 1 n-tile/wave) register-streamed gate_up prefill:
//   - `grid.x = 2` (ng=0 owns all 16 gate n-tiles, ng=1 owns all 16 up n-tiles; `grid.x = 4` for TP=1 IH=512).
//   - 1x `X_bf16` gather + `had128(X * suh)` + `q8` staging per projection into `sh.act[256 * 136]` (34.8 KiB < 64 KiB).
//   - 1x weight load + trellis decode across ALL up to 256 rows (`row_base += 256`): each wave owns 1 n-tile,
//     decodes `v2i aw[8]` (16 VGPRs) ONCE per `kb`, and runs up to 16x8 = 128 back-to-back WMMAs!
//   - ZERO weight LDS, ONLY 2 barriers per `kb` (32 barriers / 256 rows vs 256 barriers!), 16 waves/CU, 0 spills!
template <int IH = 256>
__device__ __forceinline__ void exl3_gu_pf_n16_impl(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab,
    const int* __restrict__ rows, const unsigned short* __restrict__ X_bf16,
    unsigned short* __restrict__ Y, int ng, int item) {
  constexpr int ACT_STR = 136;
  __shared__ __attribute__((aligned(16))) union {
    signed char act[256 * ACT_STR];    // 34,816 B (256 rows x 136 B, zero bank conflicts!)
#if !EXL3_MUL1_ONLY
    struct {
      signed char act[64 * ACT_STR];
      _Float16 f[64 * 128];            // 16,384 B (universal f16 fallback)
    } pf16;
#endif
  } sh;
  __shared__ int s_tok[256];
  __shared__ float sb_sc[256];
  __shared__ int sb_sum[256];

  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt <= 0) return;
  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* rec0 = (const char*)(uintptr_t)recs[us];
  const _Float16* suh_all = (const _Float16*)(uintptr_t)recs[us + 1];
  const char* meta = (const char*)(uintptr_t)recs[us + 2];

  const bool is_up = (IH == 512) ? (ng >= 2) : (ng != 0);
  const int nt_proj_base = (IH == 512) ? ((ng & 1) * 16) : 0;
  const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
  const int tok = lane & 15, hh = lane >> 4;
  const int nt_abs_base = (IH == 512) ? (ng * 16) : (is_up ? 16 : 0);
  const Exl3Proj P = exl3_gu_proj(rec0, meta, is_up);
  const _Float16* suh = is_up ? (suh_all + 2048) : suh_all;
  const u32* p_tr = P.tr + (size_t)nt_proj_base * 128u * P.w_u32;
  const u32* w_nt = p_tr + (size_t)wave * 128u * P.w_u32;

#if EXL3_K4_ONLY
  constexpr bool use_q8 = true;
  constexpr bool fast_k4 = true;
#elif EXL3_MUL1_ONLY
  constexpr bool use_q8 = true;
  const bool fast_k4 = (P.k2 == 8u);
#else
  const bool use_q8 = (P.cb == 2u);
  const bool fast_k4 = use_q8 && (P.k2 == 8u);
#endif
  if (use_q8) {
    const __amdgpu_buffer_rsrc_t wrs = EXL3_RSRC(w_nt);
    auto decode_kb = [&](int kb, v2i (&aw)[8]) {
      if (fast_k4) {
        const Exl3PlanK4 Pk4(lane);
        const int base_off = kb * 1024;
        // 4-deep rolling ring buffer in mul1/k4 builds (20 VGPRs, 0 spills); 1-deep in universal
        // exl3_moe_back (saves 10 VGPRs alongside the f16/gen fallback so scratch == 0 everywhere).
#if EXL3_MUL1_ONLY
        u64 ra0[4], ra1[4]; u32 w31[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          exl3_ld_k4_buf(wrs, base_off + i * 128, Pk4, ra0[i], ra1[i], w31[i]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          aw[i] = exl3_fragq_k4_loaded(w31[i], ra0[i], ra1[i], Pk4);
          exl3_ld_k4_buf(wrs, base_off + (i + 4) * 128, Pk4, ra0[i], ra1[i], w31[i]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
          aw[4 + i] = exl3_fragq_k4_loaded(w31[i], ra0[i], ra1[i], Pk4);
#else
        u64 ra0, ra1; u32 w31;
        exl3_ld_k4_buf(wrs, base_off, Pk4, ra0, ra1, w31);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          u64 na0 = 0, na1 = 0; u32 nw31 = 0;
          if (b + 1 < 8) exl3_ld_k4_buf(wrs, base_off + (b + 1) * 128, Pk4, na0, na1, nw31);
          aw[b] = exl3_fragq_k4_loaded(w31, ra0, ra1, Pk4);
          if (b + 1 < 8) { ra0 = na0; ra1 = na1; w31 = nw31; }
        }
#endif
      } else {
#if !EXL3_K4_ONLY
#pragma unroll
        for (int k = 0; k < 8; ++k)
          aw[k] = exl3_fragq_gen(w_nt + (size_t)(kb * 8 + k) * P.w_u32, P.w_u32, P.k2, lane);
#endif
      }
    };

    const int base_act_off = tok * ACT_STR + 8 * hh;
    for (int row_base = 0; row_base < cnt; row_base += 256) {
      const int cm = min(256, cnt - row_base);
      const int ntb = (cm + 15) >> 4;
      if (tid < cm) {
        s_tok[tid] = rows[r0 + row_base + tid];
      } else if (tid < 256) {
        sb_sc[tid] = 0.f;
        sb_sum[tid] = 0;
      }
      exl3_lds_bar();
      v8f a0 = {}, a1 = {}, a2 = {}, a3 = {};
      v8f a4 = {}, a5 = {}, a6 = {}, a7 = {};
      v8f a8 = {}, a9 = {}, a10 = {}, a11 = {};
      v8f a12 = {}, a13 = {}, a14 = {}, a15 = {};

      // Zero per-tile pointer VGPRs: every tile offset folds into the 16-bit ds_load immediate!
      auto do_mb = [&](const v2i (&aw)[8], int mb, v8f& dst) {
        if (mb < ntb) {
          const signed char* px = sh.act + base_act_off + mb * (16 * ACT_STR);
          v8i ai = {};
#pragma unroll
          for (int kt = 0; kt < 8; ++kt) ai = exl3_mmaq(aw[kt], exl3_bfragq(px + kt * 16), ai);
          const int m = mb * 16 + tok;
          const float sc = sb_sc[m];
          const float sk = sc * EXL3_K4, sb = sc * (EXL3_C0 * (float)sb_sum[m]);
#pragma unroll
          for (int i = 0; i < 8; ++i) dst[i] += sk * (float)ai[i] + sb;
        }
      };

#pragma unroll 1
      for (int kb = 0; kb < 16; ++kb) {
        exl3_stage_gu_kblock_fn<16, true, ACT_STR, (EXL3_MUL1_ONLY != 0)>(
            X_bf16, [&](int m) { return s_tok[m]; }, cm, suh, kb, sh.act, nullptr, sb_sc, sb_sum);
        v2i aw[8];
        decode_kb(kb, aw);
        exl3_lds_bar();

        do_mb(aw, 0, a0); do_mb(aw, 1, a1); do_mb(aw, 2, a2); do_mb(aw, 3, a3);
        if (4 < ntb) { do_mb(aw, 4, a4); do_mb(aw, 5, a5); do_mb(aw, 6, a6); do_mb(aw, 7, a7); }
        if (8 < ntb) { do_mb(aw, 8, a8); do_mb(aw, 9, a9); do_mb(aw, 10, a10); do_mb(aw, 11, a11); }
        if (12 < ntb) { do_mb(aw, 12, a12); do_mb(aw, 13, a13); do_mb(aw, 14, a14); do_mb(aw, 15, a15); }
        if (kb + 1 < 16 || row_base + 256 < cnt) exl3_lds_bar();
      }

      auto store_mb = [&](int mb, const v8f& v) {
        if (mb < ntb) {
          const int m_idx = mb * 16 + tok;
          if (m_idx < cm) {
            unsigned short* y0 =
                Y + (size_t)(r0 + row_base + m_idx) * (2 * IH) + 16 * (nt_abs_base + wave) + 8 * hh;
            u32 pk[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
              pk[i] = (u32)exl3_bf16_rne(v[2 * i]) | ((u32)exl3_bf16_rne(v[2 * i + 1]) << 16);
            *reinterpret_cast<uint4*>(y0) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
          }
        }
      };
      store_mb(0, a0); store_mb(1, a1); store_mb(2, a2); store_mb(3, a3);
      if (4 < ntb) { store_mb(4, a4); store_mb(5, a5); store_mb(6, a6); store_mb(7, a7); }
      if (8 < ntb) { store_mb(8, a8); store_mb(9, a9); store_mb(10, a10); store_mb(11, a11); }
      if (12 < ntb) { store_mb(12, a12); store_mb(13, a13); store_mb(14, a14); store_mb(15, a15); }
    }
    return;
  }

#if !EXL3_MUL1_ONLY
  // Universal f16 fallback (mcg / 3inst codebooks): 16 waves = 1 n-tile/wave across all 16 n-tiles
  for (int row_base = 0; row_base < cnt; row_base += 64) {
    const int cm = min(64, cnt - row_base);
    const int ntb = (cm + 15) >> 4;
    v8f acc[4] = {{}, {}, {}, {}};
    int m_cl[4];
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
      const int m = mb * 16 + tok;
      m_cl[mb] = (m < cm) ? m : 0;
    }
#pragma unroll 1
    for (int kb = 0; kb < 16; ++kb) {
      exl3_stage_gu_kblock<16, false>(
          X_bf16, rows, r0 + row_base, cm, suh, kb, sh.pf16.act, sh.pf16.f, sb_sc, sb_sum);
      __syncthreads();
#pragma unroll 1
      for (int kt = 0; kt < 8; ++kt) {
        const v8h af = exl3_fragf_gen(w_nt + (size_t)(kb * 8 + kt) * P.w_u32, P.w_u32, P.k2, P.cb, lane);
#pragma unroll
        for (int mb = 0; mb < 4; ++mb) {
          if (mb < ntb) {
            const v8h bf = exl3_bfragf(sh.pf16.f + m_cl[mb] * 128 + kt * 16 + 4 * hh);
            acc[mb] = exl3_mmaf(af, bf, acc[mb]);
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
      const int m_idx = mb * 16 + tok;
      if (m_idx < cm) {
        unsigned short* y0 = Y + (size_t)(r0 + row_base + m_idx) * (2 * IH) + 16 * (nt_abs_base + wave) + 8 * hh;
#pragma unroll
        for (int i = 0; i < 8; ++i) y0[i] = exl3_bf16_rne(acc[mb][i]);
      }
    }
  }
#endif
}

// MT=4 (64 rows per decoded trellis weight) prefill fused down + `had128 * down.svh` epilogue
// (fallback for universal `exl3_moe_back` supporting `mcg`/`3inst`; `exl3_mul1_back` & `exl3_k4_back`
// dispatch weight-stationary `tqd4i_dn_pf_epi_w4n2{,_i512}`).
template <int IH = 256>
__device__ __forceinline__ void exl3_dn_pf_epi_impl(
    const unsigned long long* __restrict__ recs, const unsigned long long* __restrict__ xdn,
    const int* __restrict__ tab, const int* __restrict__ rows,
    const signed char* __restrict__ Q, const float* __restrict__ QS, const int* __restrict__ SAD,
    unsigned short* __restrict__ Y, int nb, int item) {
  constexpr int KT = IH / 16;
  __shared__ float y128[16 * 128];
  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt <= 0) return;
  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* meta = (const char*)(uintptr_t)recs[us + 2];
  const _Float16* svd = (const _Float16*)(uintptr_t)xdn[us + 1] + nb * 128;
  const Exl3Proj P = exl3_dn_proj(meta);

  const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
  const int tok = lane & 15, hh = lane >> 4;
  const int nt = nb * 8 + wave;
  const u32* w_nt = P.tr + (size_t)nt * (size_t)KT * P.w_u32;
#if EXL3_K4_ONLY
  constexpr bool use_q8 = true;
  constexpr bool fast_k4 = true;
#elif EXL3_MUL1_ONLY
  constexpr bool use_q8 = true;
  const bool fast_k4 = (P.k2 == 8u);
#else
  const bool use_q8 = (P.cb == 2u);
  const bool fast_k4 = use_q8 && (P.k2 == 8u);
#endif
  const Exl3PlanK4 Pk4(lane);
  const __amdgpu_buffer_rsrc_t wrs = EXL3_RSRC(w_nt);

  float sv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) sv[j] = (float)svd[4 * lane + j];

  for (int tb0 = 0; tb0 < cnt; tb0 += 64) {
    const int cm = min(64, cnt - tb0);
    const int ntb = (cm + 15) >> 4;
    int rr[4];
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
      const int m = mb * 16 + tok;
      rr[mb] = rows[r0 + tb0 + (m < cm ? m : 0)];
    }

    if (use_q8) {
      v8i ai[4] = {{}, {}, {}, {}};
      if (fast_k4) {
        u64 ra0, ra1; u32 w31;
        exl3_ld_k4_buf(wrs, 0, Pk4, ra0, ra1, w31);
#pragma unroll 1
        for (int kt = 0; kt < KT; ++kt) {
          u64 na0 = 0, na1 = 0; u32 nw31 = 0;
          if (kt + 1 < KT) exl3_ld_k4_buf(wrs, (kt + 1) * 128, Pk4, na0, na1, nw31);
          const v2i af = exl3_fragq_k4_loaded(w31, ra0, ra1, Pk4);
#pragma unroll
          for (int mb = 0; mb < 4; ++mb) {
            if (mb < ntb) {
              const v2i bf = exl3_bfragq(Q + (size_t)rr[mb] * IH + 8 * hh + kt * 16);
              ai[mb] = exl3_mmaq(af, bf, ai[mb]);
            }
          }
          ra0 = na0; ra1 = na1; w31 = nw31;
        }
      } else {
#if !EXL3_K4_ONLY
#pragma unroll 1
        for (int kt = 0; kt < KT; ++kt) {
          const u32* t = w_nt + (size_t)kt * P.w_u32;
          const v2i af = exl3_fragq_gen(t, P.w_u32, P.k2, lane);
#pragma unroll
          for (int mb = 0; mb < 4; ++mb) {
            if (mb < ntb) {
              const v2i bf = exl3_bfragq(Q + (size_t)rr[mb] * IH + 8 * hh + kt * 16);
              ai[mb] = exl3_mmaq(af, bf, ai[mb]);
            }
          }
        }
#endif
      }
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) {
        if (mb < ntb) {
          const int M_b = min(16, cm - mb * 16);
          if (tok < M_b) {
            float* yp = y128 + tok * 128 + wave * 16 + 8 * hh;
            const float s = QS[rr[mb]], b = EXL3_C0 * (float)SAD[rr[mb]];
#pragma unroll
            for (int i = 0; i < 8; ++i) yp[i] = s * (EXL3_K4 * (float)ai[mb][i] + b);
          }
          __syncthreads();
          for (int m = wave; m < M_b; m += 8) {
            const float* yp = y128 + m * 128 + 4 * lane;
            float v[4] = {yp[0], yp[1], yp[2], yp[3]};
            exl3_had128_wave(v, lane);
            u32 w[2];
#pragma unroll
            for (int j = 0; j < 2; ++j)
              w[j] = (u32)exl3_bf16_rne(v[2 * j] * sv[2 * j]) |
                     ((u32)exl3_bf16_rne(v[2 * j + 1] * sv[2 * j + 1]) << 16);
            *reinterpret_cast<uint2*>(Y + (size_t)(r0 + tb0 + mb * 16 + m) * 2048 + nb * 128 + 4 * lane) = make_uint2(w[0], w[1]);
          }
          if (mb + 1 < ntb || tb0 + 64 < cnt) __syncthreads();
        }
      }
    } else {
#if !EXL3_MUL1_ONLY
      v8f acc[4] = {{}, {}, {}, {}};
#pragma unroll 1
      for (int kt = 0; kt < KT; ++kt) {
        const u32* t = w_nt + (size_t)kt * P.w_u32;
        const v8h af = exl3_fragf_gen(t, P.w_u32, P.k2, P.cb, lane);
#pragma unroll
        for (int mb = 0; mb < 4; ++mb) {
          if (mb < ntb) {
            const signed char* qm = Q + (size_t)rr[mb] * IH + 8 * hh + kt * 16;
            const float s = QS[rr[mb]];
            v8h bf;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              bf[j] = (_Float16)((float)qm[j] * s);
              bf[4 + j] = (_Float16)((float)qm[4 + j] * s);
            }
            acc[mb] = exl3_mmaf(af, bf, acc[mb]);
          }
        }
      }
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) {
        if (mb < ntb) {
          const int M_b = min(16, cm - mb * 16);
          if (tok < M_b) {
            float* yp = y128 + tok * 128 + wave * 16 + 8 * hh;
#pragma unroll
            for (int i = 0; i < 8; ++i) yp[i] = acc[mb][i];
          }
          __syncthreads();
          for (int m = wave; m < M_b; m += 8) {
            const float* yp = y128 + m * 128 + 4 * lane;
            float v[4] = {yp[0], yp[1], yp[2], yp[3]};
            exl3_had128_wave(v, lane);
            u32 w[2];
#pragma unroll
            for (int j = 0; j < 2; ++j)
              w[j] = (u32)exl3_bf16_rne(v[2 * j] * sv[2 * j]) |
                     ((u32)exl3_bf16_rne(v[2 * j + 1] * sv[2 * j + 1]) << 16);
            *reinterpret_cast<uint2*>(Y + (size_t)(r0 + tb0 + mb * 16 + m) * 2048 + nb * 128 + 4 * lane) = make_uint2(w[0], w[1]);
          }
          if (mb + 1 < ntb || tb0 + 64 < cnt) __syncthreads();
        }
      }
#endif
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void tqd4_silu_w8_t256(
    const unsigned short* __restrict__ G, const unsigned long long* __restrict__ xdn, const int* __restrict__ te,
    const int* __restrict__ t0, const int* __restrict__ tr, const int* __restrict__ meta, signed char* __restrict__ Q,
    float* __restrict__ sc, int* __restrict__ sa, int rank, int e_shared) {
  (void)rank;
  const int tile = blockIdx.x;
  if (tile >= meta[0]) return;
  const int e = te[tile];
  if (e == e_shared) return;
  const int row0 = t0[tile], M = tr[tile];
  const _Float16* __restrict__ aux = (const _Float16*)(uintptr_t)xdn[3 * (size_t)e + 2];
  const Exl3SiluAux<256> A(aux, threadIdx.x & 31);
  exl3_silu_tile_pipelined<256>(row0, M, G, A, Q, sc, sa);
}

extern "C" __global__ __launch_bounds__(256) void tqd4_silu_w8_t256_i512(
    const unsigned short* __restrict__ G, const unsigned long long* __restrict__ xdn, const int* __restrict__ te,
    const int* __restrict__ t0, const int* __restrict__ tr, const int* __restrict__ meta, signed char* __restrict__ Q,
    float* __restrict__ sc, int* __restrict__ sa, int rot_code, int e_shared) {
  (void)rot_code;
  const int tile = blockIdx.x;
  if (tile >= meta[0]) return;
  const int e = te[tile];
  if (e == e_shared) return;
  const int row0 = t0[tile], M = tr[tile];
  const _Float16* __restrict__ aux = (const _Float16*)(uintptr_t)xdn[3 * (size_t)e + 2];
  const Exl3SiluAux<512> A(aux, threadIdx.x & 31);
  exl3_silu_tile_pipelined<512>(row0, M, G, A, Q, sc, sa);
}

extern "C" __global__ __launch_bounds__(256) void tqd4_epi_w8_t256(
    unsigned short* __restrict__ Y, const unsigned long long* __restrict__ xdn, const int* __restrict__ te,
    const int* __restrict__ t0, const int* __restrict__ tr, const int* __restrict__ meta, int e_shared) {
  const int tile = blockIdx.x;
  if (tile >= meta[0]) return;
  const int e = te[tile];
  if (e == e_shared) return;
  const int row0 = t0[tile], M = tr[tile];
  const _Float16* __restrict__ svd = (const _Float16*)(uintptr_t)xdn[3 * (size_t)e + 1];
  for (int m = threadIdx.x >> 5; m < M; m += 8) exl3_epi_row_wave(Y + (size_t)(row0 + m) * 2048, svd);
}

extern "C" __global__ __launch_bounds__(256) void tqd4h_gu_pf_g16(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows,
    const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa,
    unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_ntile_impl<8>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 12))) void tqd4i_gu_pf_n2_g16(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows,
    const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa,
    unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_pf_n16_impl(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 12))) void tqd4i_gu_pf_n2_g8(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows,
    const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa,
    unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_pf_n16_impl(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 12))) void tqd4i_gu_pf_n4_g8_i512(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows,
    const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa,
    unsigned short* __restrict__ Y) {
  (void)sx; (void)sa;
  exl3_gu_pf_n16_impl<512>(recs, tab, rows, reinterpret_cast<const unsigned short*>(X), Y, (int)blockIdx.x, (int)blockIdx.y);
}

extern "C" __global__ __launch_bounds__(256) void tqd4i_dn_pf_epi(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows,
    const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa,
    unsigned short* __restrict__ Y, const unsigned long long* __restrict__ xdn) {
  exl3_dn_pf_epi_impl<256>(recs, xdn, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}

extern "C" __global__ __launch_bounds__(256) void tqd4i_dn_pf_epi_i512(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows,
    const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa,
    unsigned short* __restrict__ Y, const unsigned long long* __restrict__ xdn) {
  exl3_dn_pf_epi_impl<512>(recs, xdn, tab, rows, X, sx, sa, Y, (int)blockIdx.x, (int)blockIdx.y);
}

#if EXL3_MUL1_ONLY
// Weight-stationary 4-wave (128-thread), 2-N-tile/wave, bf16-LDS EXL3 mul1 prefill down+epi:
//   - Decodes ALL 16 k-tiles of BOTH n-tiles ONCE per expert tile into `v2i a0[16], a1[16]` (ZERO
//     weight re-decoding even at cnt=256 rows = up to 16x reuse!)
//   - Supports K=4 via EXL3_RSRC buffer loads (`exl3_k4_back`) and mixed mul1 bitrates (`exl3_mul1_back`).
//   - Stages 32x256 int8 activations via coalesced uint4 loads into `sX[32 * 272]` (8x reuse!)
//   - 17.4 KiB total LDS (3 WGs/CU), 64 back-to-back LDS+VGPR WMMAs per 32 rows.
static __device__ __forceinline__ void exl3_dn_l16_store(
    const v8i& acc, int col_off, int lrow, float s, float b, unsigned short* __restrict__ L16) {
#pragma clang fp contract(off)
  u32 pk[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v0 = s * (EXL3_K4 * (float)acc[2 * i] + b);
    const float v1 = s * (EXL3_K4 * (float)acc[2 * i + 1] + b);
    pk[i] = (u32)exl3_bf16_rne(v0) | ((u32)exl3_bf16_rne(v1) << 16);
  }
  *reinterpret_cast<uint4*>(L16 + lrow * 136 + col_off) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
}

#if EXL3_K4_ONLY
#define EXL3_DN_W4N2_WPEU __attribute__((amdgpu_waves_per_eu(10, 12)))
#else
#define EXL3_DN_W4N2_WPEU
#endif
extern "C" __global__ __launch_bounds__(128) EXL3_DN_W4N2_WPEU void tqd4i_dn_pf_epi_w4n2(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows,
    const signed char* __restrict__ Q, const float* __restrict__ QS, const int* __restrict__ SAD,
    unsigned short* __restrict__ Y, const unsigned long long* __restrict__ xdn) {
  constexpr int K = 256, KT = 16, SX_STR = 272, LS = 136;
  // Union disjoint L16 (8,704 B) and sX (8,704 B) -> cuts LDS 17,408 -> 8,704 B (3 -> 4 WGs/CU!).
  __shared__ __attribute__((aligned(16))) union {
    unsigned short L16[32 * LS];
    signed char sX[32 * SX_STR];
  } sh;

  const int tid = threadIdx.x, nb = (int)blockIdx.x, item = (int)blockIdx.y;
  const int lane = tid & 31, tok = lane & 15, hh = lane >> 4;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt <= 0) return;

  const int ntt = (cnt + 15) >> 4;
  const int lr = tid >> 4, lc = (tid & 15) * 16;

  // Overlap initial sX (tb = 0) global gather with w0/w1 trellis weight loads & decode!
  {
    const bool has1_0 = 1 < ntt;
    for (int rbase = 0; rbase < (has1_0 ? 32 : 16); rbase += 8) {
      const int tok_l = rbase + lr;
      const int src_r = tok_l < cnt ? rows[r0 + tok_l] : 0;
      *reinterpret_cast<uint4*>(sh.sX + (rbase + lr) * SX_STR + lc) =
          *reinterpret_cast<const uint4*>(Q + (size_t)src_r * K + lc);
    }
  }

  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* meta = (const char*)(uintptr_t)recs[us + 2];
  const _Float16* svd = (const _Float16*)(uintptr_t)xdn[us + 1] + nb * 128;
  const Exl3Proj P = exl3_dn_proj(meta);
  const Exl3PlanK4 Pk4(lane);

  const int nt0 = nb * 8 + wave * 2, nt1 = nt0 + 1;
  const u32* w0 = P.tr + (size_t)nt0 * 16u * P.w_u32;
  const u32* w1 = P.tr + (size_t)nt1 * 16u * P.w_u32;

  v2i a0[KT], a1[KT];
#if EXL3_K4_ONLY
  constexpr bool fast_k4 = true;
#else
  const bool fast_k4 = (P.k2 == 8u);
#endif
  if (fast_k4) {
    const __amdgpu_buffer_rsrc_t wrs0 = EXL3_RSRC(w0);
    const __amdgpu_buffer_rsrc_t wrs1 = EXL3_RSRC(w1);
    // 4-deep rolling ring buffer across all 32 k-tiles (w0 then w1): 4x GDDR6 MLP with only 20 VGPRs!
    u64 ra0[4], ra1[4]; u32 w31[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) exl3_ld_k4_buf(wrs0, i * 128, Pk4, ra0[i], ra1[i], w31[i]);
#pragma unroll
    for (int b = 0; b < KT; ++b) {
      const int s = b & 3;
      a0[b] = exl3_fragq_k4_loaded(w31[s], ra0[s], ra1[s], Pk4);
      if (b + 4 < KT)
        exl3_ld_k4_buf(wrs0, (b + 4) * 128, Pk4, ra0[s], ra1[s], w31[s]);
      else
        exl3_ld_k4_buf(wrs1, (b + 4 - KT) * 128, Pk4, ra0[s], ra1[s], w31[s]);
    }
#pragma unroll
    for (int b = 0; b < KT; ++b) {
      const int s = b & 3;
      a1[b] = exl3_fragq_k4_loaded(w31[s], ra0[s], ra1[s], Pk4);
      if (b + 4 < KT)
        exl3_ld_k4_buf(wrs1, (b + 4) * 128, Pk4, ra0[s], ra1[s], w31[s]);
    }
  } else {
#if !EXL3_K4_ONLY
#pragma unroll 4
    for (int kt = 0; kt < KT; ++kt) {
      a0[kt] = exl3_fragq_gen(w0 + (size_t)kt * P.w_u32, P.w_u32, P.k2, lane);
      a1[kt] = exl3_fragq_gen(w1 + (size_t)kt * P.w_u32, P.w_u32, P.k2, lane);
    }
#endif
  }

  const int hw_id = tid >> 4, hl = tid & 15;
  const uint4 sv_pk = *reinterpret_cast<const uint4*>(svd + 8 * hl);
  const int col0 = wave * 32 + 8 * hh, col1 = col0 + 16;

  for (int tb = 0; tb < ntt; tb += 2) {
    const bool has1 = (tb + 1) < ntt;
    if (tb > 0) {
      for (int rbase = 0; rbase < (has1 ? 32 : 16); rbase += 8) {
        const int tok_l = 16 * tb + rbase + lr;
        const int src_r = tok_l < cnt ? rows[r0 + tok_l] : 0;
        *reinterpret_cast<uint4*>(sh.sX + (rbase + lr) * SX_STR + lc) =
            *reinterpret_cast<const uint4*>(Q + (size_t)src_r * K + lc);
      }
    }
    exl3_lds_bar();
    const signed char* px0 = sh.sX + tok * SX_STR + 8 * hh;
    v8i acc00 = {}, acc01 = {};
    if (has1) {
      const signed char* px1 = sh.sX + (16 + tok) * SX_STR + 8 * hh;
      v8i acc10 = {}, acc11 = {};
#pragma unroll
      for (int j = 0; j < KT; ++j) {
        const v2i x0 = exl3_bfragq(px0 + 16 * j);
        const v2i x1 = exl3_bfragq(px1 + 16 * j);
        acc00 = exl3_mmaq(a0[j], x0, acc00);
        acc01 = exl3_mmaq(a1[j], x0, acc01);
        acc10 = exl3_mmaq(a0[j], x1, acc10);
        acc11 = exl3_mmaq(a1[j], x1, acc11);
      }
      // Disjoint LDS union: ensure all waves finished reading sX before writing L16.
      exl3_lds_bar();
      const int tok0 = 16 * tb + tok, tok1 = tok0 + 16;
      if (tok0 < cnt) {
        const int rr0 = rows[r0 + tok0];
        const float s0 = QS[rr0], b0 = EXL3_C0 * (float)SAD[rr0];
        exl3_dn_l16_store(acc00, col0, tok, s0, b0, sh.L16);
        exl3_dn_l16_store(acc01, col1, tok, s0, b0, sh.L16);
      }
      if (tok1 < cnt) {
        const int rr1 = rows[r0 + tok1];
        const float s1 = QS[rr1], b1 = EXL3_C0 * (float)SAD[rr1];
        exl3_dn_l16_store(acc10, col0, 16 + tok, s1, b1, sh.L16);
        exl3_dn_l16_store(acc11, col1, 16 + tok, s1, b1, sh.L16);
      }
    } else {
#pragma unroll
      for (int j = 0; j < KT; ++j) {
        const v2i x0 = exl3_bfragq(px0 + 16 * j);
        acc00 = exl3_mmaq(a0[j], x0, acc00);
        acc01 = exl3_mmaq(a1[j], x0, acc01);
      }
      exl3_lds_bar();
      const int tok0 = 16 * tb + tok;
      if (tok0 < cnt) {
        const int rr0 = rows[r0 + tok0];
        const float s0 = QS[rr0], b0 = EXL3_C0 * (float)SAD[rr0];
        exl3_dn_l16_store(acc00, col0, tok, s0, b0, sh.L16);
        exl3_dn_l16_store(acc01, col1, tok, s0, b0, sh.L16);
      }
    }
    exl3_lds_bar();
    const int mr = min(32, cnt - 16 * tb);
    const u32 sv_w[4] = {sv_pk.x, sv_pk.y, sv_pk.z, sv_pk.w};
    for (int m = hw_id; m < mr; m += 8) {
      const uint4 r4 = *reinterpret_cast<const uint4*>(sh.L16 + m * LS + 8 * hl);
      const u32 rw[4] = {r4.x, r4.y, r4.z, r4.w};
      float v[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[2 * j] = exl3_bf16f((unsigned short)(rw[j] & 0xFFFFu));
        v[2 * j + 1] = exl3_bf16f((unsigned short)(rw[j] >> 16));
      }
      exl3_had128_unscaled_hw16(v, hl);
      u32 w[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        union { u32 u; _Float16 h[2]; } shv = {sv_w[j]};
        const float y0 = v[2 * j] * ((float)shv.h[0] * EXL3_RS);
        const float y1 = v[2 * j + 1] * ((float)shv.h[1] * EXL3_RS);
        w[j] = (u32)exl3_bf16_rne(y0) | ((u32)exl3_bf16_rne(y1) << 16);
      }
      *reinterpret_cast<uint4*>(Y + (size_t)(r0 + 16 * tb + m) * 2048 + nb * 128 + 8 * hl) =
          make_uint4(w[0], w[1], w[2], w[3]);
    }
    if (tb + 2 < ntt) exl3_lds_bar();
  }
}

// TP=1 (K = 512, KT = 32) 4-wave (128-thread), 2-N-tile/wave, bf16-LDS EXL3 mul1 prefill down+epi:
// Streams two 256-col K-halves through the same 8,704 B unioned LDS (4 WGs/CU, 0 register spills).
extern "C" __global__ __launch_bounds__(128) void tqd4i_dn_pf_epi_w4n2_i512(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows,
    const signed char* __restrict__ Q, const float* __restrict__ QS, const int* __restrict__ SAD,
    unsigned short* __restrict__ Y, const unsigned long long* __restrict__ xdn) {
  constexpr int K = 512, KH = 256, KT = 32, KTH = 16, SX_STR = 272, LS = 136;
  __shared__ __attribute__((aligned(16))) union {
    unsigned short L16[32 * LS];
    signed char sX[32 * SX_STR];
  } sh;

  const int tid = threadIdx.x, nb = (int)blockIdx.x, item = (int)blockIdx.y;
  const int lane = tid & 31, tok = lane & 15, hh = lane >> 4;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt <= 0) return;

  const int ntt = (cnt + 15) >> 4;
  const int lr = tid >> 4, lc = (tid & 15) * 16;

  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* meta = (const char*)(uintptr_t)recs[us + 2];
  const _Float16* svd = (const _Float16*)(uintptr_t)xdn[us + 1] + nb * 128;
  const Exl3Proj P = exl3_dn_proj(meta);
  const Exl3PlanK4 Pk4(lane);

  const int nt0 = nb * 8 + wave * 2, nt1 = nt0 + 1;
  const u32* w0 = P.tr + (size_t)nt0 * (size_t)KT * P.w_u32;
  const u32* w1 = P.tr + (size_t)nt1 * (size_t)KT * P.w_u32;
#if EXL3_K4_ONLY
  constexpr bool fast_k4 = true;
#else
  const bool fast_k4 = (P.k2 == 8u);
#endif
  const __amdgpu_buffer_rsrc_t wrs0 = EXL3_RSRC(w0);
  const __amdgpu_buffer_rsrc_t wrs1 = EXL3_RSRC(w1);

  const int hw_id = tid >> 4, hl = tid & 15;
  const uint4 sv_pk = *reinterpret_cast<const uint4*>(svd + 8 * hl);
  const int col0 = wave * 32 + 8 * hh, col1 = col0 + 16;

  for (int tb = 0; tb < ntt; tb += 2) {
    const bool has1 = (tb + 1) < ntt;
    v8i acc00 = {}, acc01 = {}, acc10 = {}, acc11 = {};
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int k_off = kh * KH;
      for (int rbase = 0; rbase < (has1 ? 32 : 16); rbase += 8) {
        const int tok_l = 16 * tb + rbase + lr;
        const int src_r = tok_l < cnt ? rows[r0 + tok_l] : 0;
        *reinterpret_cast<uint4*>(sh.sX + (rbase + lr) * SX_STR + lc) =
            *reinterpret_cast<const uint4*>(Q + (size_t)src_r * K + k_off + lc);
      }
      u64 a0_0 = 0, a0_1 = 0, a1_0 = 0, a1_1 = 0;
      u32 w31_0 = 0, w31_1 = 0;
      if (fast_k4) {
        const int soff0 = kh * KTH * 128;
        exl3_ld_k4_buf(wrs0, soff0, Pk4, a0_0, a0_1, w31_0);
        exl3_ld_k4_buf(wrs1, soff0, Pk4, a1_0, a1_1, w31_1);
      }
      exl3_lds_bar();
      const signed char* px0 = sh.sX + tok * SX_STR + 8 * hh;
      const signed char* px1 = sh.sX + (16 + tok) * SX_STR + 8 * hh;
      if (fast_k4) {
#pragma unroll 2
        for (int kt = 0; kt < KTH; ++kt) {
          u64 na0_0 = 0, na0_1 = 0, na1_0 = 0, na1_1 = 0;
          u32 nw31_0 = 0, nw31_1 = 0;
          if (kt + 1 < KTH) {
            const int soff = (kh * KTH + kt + 1) * 128;
            exl3_ld_k4_buf(wrs0, soff, Pk4, na0_0, na0_1, nw31_0);
            exl3_ld_k4_buf(wrs1, soff, Pk4, na1_0, na1_1, nw31_1);
          }
          const v2i af0 = exl3_fragq_k4_loaded(w31_0, a0_0, a0_1, Pk4);
          const v2i af1 = exl3_fragq_k4_loaded(w31_1, a1_0, a1_1, Pk4);
          const v2i x0 = exl3_bfragq(px0 + 16 * kt);
          acc00 = exl3_mmaq(af0, x0, acc00);
          acc01 = exl3_mmaq(af1, x0, acc01);
          if (has1) {
            const v2i x1 = exl3_bfragq(px1 + 16 * kt);
            acc10 = exl3_mmaq(af0, x1, acc10);
            acc11 = exl3_mmaq(af1, x1, acc11);
          }
          a0_0 = na0_0; a0_1 = na0_1; w31_0 = nw31_0;
          a1_0 = na1_0; a1_1 = na1_1; w31_1 = nw31_1;
        }
      } else {
#if !EXL3_K4_ONLY
#pragma unroll 1
        for (int kt = 0; kt < KTH; ++kt) {
          const int k_abs = kh * KTH + kt;
          const v2i af0 = exl3_fragq_gen(w0 + (size_t)k_abs * P.w_u32, P.w_u32, P.k2, lane);
          const v2i af1 = exl3_fragq_gen(w1 + (size_t)k_abs * P.w_u32, P.w_u32, P.k2, lane);
          const v2i x0 = exl3_bfragq(px0 + 16 * kt);
          acc00 = exl3_mmaq(af0, x0, acc00);
          acc01 = exl3_mmaq(af1, x0, acc01);
          if (has1) {
            const v2i x1 = exl3_bfragq(px1 + 16 * kt);
            acc10 = exl3_mmaq(af0, x1, acc10);
            acc11 = exl3_mmaq(af1, x1, acc11);
          }
        }
#endif
      }
      exl3_lds_bar();
    }
    const int tok0 = 16 * tb + tok;
    if (tok0 < cnt) {
      const int rr0 = rows[r0 + tok0];
      const float s0 = QS[rr0], b0 = EXL3_C0 * (float)SAD[rr0];
      exl3_dn_l16_store(acc00, col0, tok, s0, b0, sh.L16);
      exl3_dn_l16_store(acc01, col1, tok, s0, b0, sh.L16);
    }
    if (has1) {
      const int tok1 = tok0 + 16;
      if (tok1 < cnt) {
        const int rr1 = rows[r0 + tok1];
        const float s1 = QS[rr1], b1 = EXL3_C0 * (float)SAD[rr1];
        exl3_dn_l16_store(acc10, col0, 16 + tok, s1, b1, sh.L16);
        exl3_dn_l16_store(acc11, col1, 16 + tok, s1, b1, sh.L16);
      }
    }
    exl3_lds_bar();
    const int mr = min(32, cnt - 16 * tb);
    const u32 sv_w[4] = {sv_pk.x, sv_pk.y, sv_pk.z, sv_pk.w};
    for (int m = hw_id; m < mr; m += 8) {
      const uint4 r4 = *reinterpret_cast<const uint4*>(sh.L16 + m * LS + 8 * hl);
      const u32 rw[4] = {r4.x, r4.y, r4.z, r4.w};
      float v[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[2 * j] = exl3_bf16f((unsigned short)(rw[j] & 0xFFFFu));
        v[2 * j + 1] = exl3_bf16f((unsigned short)(rw[j] >> 16));
      }
      exl3_had128_unscaled_hw16(v, hl);
      u32 w[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        union { u32 u; _Float16 h[2]; } shv = {sv_w[j]};
        const float y0 = v[2 * j] * ((float)shv.h[0] * EXL3_RS);
        const float y1 = v[2 * j + 1] * ((float)shv.h[1] * EXL3_RS);
        w[j] = (u32)exl3_bf16_rne(y0) | ((u32)exl3_bf16_rne(y1) << 16);
      }
      *reinterpret_cast<uint4*>(Y + (size_t)(r0 + 16 * tb + m) * 2048 + nb * 128 + 8 * hl) =
          make_uint4(w[0], w[1], w[2], w[3]);
    }
    if (tb + 2 < ntt) exl3_lds_bar();
  }
}
#endif

extern "C" __global__ __launch_bounds__(256) void tqd4_back_h2_tk_i512(
    signed char *__restrict__ A, float *__restrict__ As,
    const unsigned long long *__restrict__ xgu, const unsigned long long *__restrict__ xdn,
    const int *__restrict__ tile_expert, const int *__restrict__ tile_row0,
    const int *__restrict__ tile_rows, const int *__restrict__ row_tok,
    const int *__restrict__ meta, int *__restrict__ Pgu, int *__restrict__ Pdn,
    int *__restrict__ cgu, int *__restrict__ cdn, __bf16 *__restrict__ GU,
    signed char *__restrict__ Q, float *__restrict__ QS, __bf16 *__restrict__ Y,
    const float *__restrict__ topk_w, const int *__restrict__ route_pos,
    const __bf16 *__restrict__ wsg, const __bf16 *__restrict__ bi, __bf16 *__restrict__ sg,
    __bf16 *__restrict__ out, int *__restrict__ sync, int T, int Pmax, int tc,
    const float *__restrict__ tsh, const u32 *__restrict__ tqs, signed char *__restrict__ XT,
    float *__restrict__ XS, int *__restrict__ XA, int *__restrict__ SAD, int e_sh, int rank) {
  exl3_back_impl<-1, 512>(A, As, xgu, xdn, tile_expert, tile_row0, tile_rows, row_tok, meta, Pgu, Pdn, cgu, cdn, GU, Q, QS, Y,
      topk_w, route_pos, wsg, bi, sg, out, sync, T, Pmax, tc, tsh, tqs, XT, XS, XA, SAD, e_sh, rank, FarArgs{});
}

extern "C" __global__ __launch_bounds__(256) void tqd4_back_h2_tk(
    signed char *__restrict__ A, float *__restrict__ As,
    const unsigned long long *__restrict__ xgu, const unsigned long long *__restrict__ xdn,
    const int *__restrict__ tile_expert, const int *__restrict__ tile_row0,
    const int *__restrict__ tile_rows, const int *__restrict__ row_tok,
    const int *__restrict__ meta, int *__restrict__ Pgu, int *__restrict__ Pdn,
    int *__restrict__ cgu, int *__restrict__ cdn, __bf16 *__restrict__ GU,
    signed char *__restrict__ Q, float *__restrict__ QS, __bf16 *__restrict__ Y,
    const float *__restrict__ topk_w, const int *__restrict__ route_pos,
    const __bf16 *__restrict__ wsg, const __bf16 *__restrict__ bi, __bf16 *__restrict__ sg,
    __bf16 *__restrict__ out, int *__restrict__ sync, int T, int Pmax, int tc,
    const float *__restrict__ tsh, const u32 *__restrict__ tqs, signed char *__restrict__ XT,
    float *__restrict__ XS, int *__restrict__ XA, int *__restrict__ SAD, int e_sh, int rank) {
  exl3_back_impl<-1>(A, As, xgu, xdn, tile_expert, tile_row0, tile_rows, row_tok, meta, Pgu, Pdn, cgu, cdn, GU, Q, QS, Y,
      topk_w, route_pos, wsg, bi, sg, out, sync, T, Pmax, tc, tsh, tqs, XT, XS, XA, SAD, e_sh, rank, FarArgs{});
}

extern "C" __global__ __launch_bounds__(256) void tqd4_back_h2_far_tk(
    signed char *__restrict__ A, float *__restrict__ As,
    const unsigned long long *__restrict__ xgu, const unsigned long long *__restrict__ xdn,
    const int *__restrict__ tile_expert, const int *__restrict__ tile_row0,
    const int *__restrict__ tile_rows, const int *__restrict__ row_tok,
    const int *__restrict__ meta, int *__restrict__ Pgu, int *__restrict__ Pdn,
    int *__restrict__ cgu, int *__restrict__ cdn, __bf16 *__restrict__ GU,
    signed char *__restrict__ Q, float *__restrict__ QS, __bf16 *__restrict__ Y,
    const float *__restrict__ topk_w, const int *__restrict__ route_pos,
    const __bf16 *__restrict__ wsg, const __bf16 *__restrict__ bi, __bf16 *__restrict__ sg,
    __bf16 *__restrict__ out, int *__restrict__ sync, int T, int Pmax, int tc,
    const float *__restrict__ tsh, const u32 *__restrict__ tqs, signed char *__restrict__ XT,
    float *__restrict__ XS, int *__restrict__ XA, int *__restrict__ SAD, int e_sh, int rank,
    FarArgs fa) {
  exl3_back_impl<0>(A, As, xgu, xdn, tile_expert, tile_row0, tile_rows, row_tok, meta, Pgu, Pdn, cgu, cdn, GU, Q, QS, Y,
      topk_w, route_pos, wsg, bi, sg, out, sync, T, Pmax, tc, tsh, tqs, XT, XS, XA, SAD, e_sh, rank, fa);
}
'''

MODES = [
    (0, "exl3_moe", "universal mul1/mcg/3inst"),
    (1, "exl3_mul1", "specialized mul1 mixed-bitrate"),
    (2, "exl3_k4", "specialized mul1 K=4"),
]


def build_front_src(mode: int, tag: str, desc: str) -> str:
    return (
        f"// GENERATED by tools/gen_exl3_moe.py -- do not edit.\n"
        f"// Native EXL3 v2 routed-expert bodies ({desc}, plugin alias `{tag}` -> `tqd4`).\n"
        f"#include <hip/hip_runtime.h>\n"
        f"#define EXL3_MODE {mode}\n"
        + EXL3_COMMON
        + EXL3_MOE_ENTRYPOINTS
    )


def build_back_src(mode: int, tag: str, desc: str) -> str:
    t46_back = open(os.path.join(HIP, "tqd46_back.hip")).read()
    cut = t46_back.index("// round-to-nearest-even fp32 -> bf16 bits")
    prefix = t46_back[:cut]
    body_start = prefix.index("#include <hip/hip_runtime.h>")
    hdr = (
        f"// GENERATED by tools/gen_exl3_moe.py -- do not edit.\n"
        f"// Native EXL3 v2 fused back-half + prefill bodies ({desc}, plugin alias `{tag}_back` -> `tqd4_back`).\n"
        f"#define EXL3_MODE {mode}\n"
    )
    return hdr + prefix[body_start:] + EXL3_BACK_TAIL


def main():
    check = "--check" in sys.argv[1:]
    targets = []
    for mode, tag, desc in MODES:
        targets.append((f"{tag}.hip", build_front_src(mode, tag, desc)))
        targets.append((f"{tag}_back.hip", build_back_src(mode, tag, desc)))
    for name, src in targets:
        path = os.path.join(HIP, name)
        if check:
            have = open(path).read() if os.path.exists(path) else ""
            if have != src:
                sys.stderr.write(f"stale: {path} (run python3 tools/gen_exl3_moe.py)\n")
                sys.exit(1)
        else:
            with open(path, "w") as f:
                f.write(src)
            print(f"wrote {path} ({len(src.splitlines())} lines)")


if __name__ == "__main__":
    main()
