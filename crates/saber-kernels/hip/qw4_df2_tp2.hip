// QW4-DF2 Phase 2 (WS-3 + WS-4): TP=2 shared-head + fused TP=2 DFlash2 drafter kernels.
// Separate object from `qw4_df2` so every shipped `qw4_df2_*` symbol keeps its exact ISA and bytes.
// Built with `-O3 -ffp-contract=off` (matching `qw4_df2`).
#include <hip/hip_runtime.h>

#include "macaq_i8.h"
#include "sar_prims.h"

#define DF_D 2048
#define DF_HD 128
#define DF_W 2048
#define DF_G 128
#define DF_CP 512
#define DF_MAXS (DF_W + 16)
#define DF_NL 5

__device__ __forceinline__ float df_bf2f(unsigned short b) { return __uint_as_float(((unsigned)b) << 16); }

__device__ __forceinline__ unsigned short df_f2bf_rne(float v) {
  const unsigned u = __float_as_uint(v);
  return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ int df_xor32_i(const int x, const int m) {
  switch (m) {
    case 16: return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
    case 8:  return __builtin_amdgcn_update_dpp(x, x, 0x168, 0xf, 0xf, false);
    case 4:  return __builtin_amdgcn_update_dpp(x, x, 0x164, 0xf, 0xf, false);
    case 2:  return __builtin_amdgcn_update_dpp(x, x, 0x162, 0xf, 0xf, false);
    default: return __builtin_amdgcn_update_dpp(x, x, 0x161, 0xf, 0xf, false);
  }
}

__device__ __forceinline__ float df_xor32_f(const float v, const int m) {
  return __builtin_bit_cast(float, df_xor32_i(__builtin_bit_cast(int, v), m));
}

__device__ __forceinline__ float df_wsum32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = v + df_xor32_f(v, o);
  return v;
}

__device__ __forceinline__ float df_bsum256(float v, float* red) {
  v = df_wsum32(v);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < 8; ++i) s = s + red[i];
  return s;
}

__device__ __forceinline__ float df_bmax256(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, df_xor32_f(v, o));
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  float m = -INFINITY;
  for (int i = 0; i < 8; ++i) m = fmaxf(m, red[i]);
  return m;
}

__device__ __forceinline__ bool df_better(float a, int ia, float b, int ib) {
  return a > b || (a == b && ia < ib);
}

// Precomputed inv_freq[j] = 1e7^(-j/64.0) for Qwen4 RoPE (eliminates FP64 pow/sin/cos on RDNA4).
__device__ static constexpr double DF_INV_FREQ[64] = {
  1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01, 4.69758881670649164e-01,
  3.65174127254837722e-01, 2.83873596475875456e-01, 2.20673406908458991e-01, 1.71543789634287902e-01,
  1.33352143216332403e-01, 1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
  4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02, 2.28757320031839559e-02,
  1.77827941003892293e-02, 1.38237222735789964e-02, 1.07460782832131743e-02, 8.35362546957826163e-03,
  6.49381631576211298e-03, 5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
  2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03, 1.11397385999480246e-03,
  8.65964323360065387e-04, 6.73170382414498242e-04, 5.23299114681494734e-04, 4.06794432108304740e-04,
  3.16227766016837939e-04, 2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
  1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05, 5.42469093701132573e-05,
  4.21696503428582224e-05, 3.27812115139345850e-05, 2.54829674797934641e-05, 1.98095677855033870e-05,
  1.53992652605949185e-05, 1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
  5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06, 2.64164832038609264e-06,
  2.05352502645714607e-06, 1.59633854428794220e-06, 1.24093776075171953e-06, 9.64661619911199141e-07,
  7.49894209332455848e-07, 5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
  2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07, 1.28639694493697462e-07,
};

// 1. Fused conv(side=0, acc=0) + per-32 symmetric int8 activation quant (matches `qw4_df2_conv` +
// `ink_act_q8_b32_v2` bit for bit). grid (M, D / 256), 256 lanes (8 waves = 8 quant groups/WG).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_conv_q8(
    const float* __restrict__ x, int ldx, const float* __restrict__ cf,
    const unsigned short* __restrict__ base, unsigned char* __restrict__ qa,
    float* __restrict__ sa) {
  const int r = blockIdx.x, t = r & 7;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int b = blockIdx.y * 8 + wave;
  const int h = b * 32 + lane;
  const int g = h >> 4;
  const float* c = cf + (long)r * DF_CP;
  const float k0 = df_bf2f(base[h]) + c[g];
  float v = k0 * x[(long)r * ldx + h];
  if (t >= 1) {
    const float k1 = df_bf2f(base[DF_D + h]) + c[DF_G + g];
    v = v + k1 * x[(long)(r - 1) * ldx + h];
  }
  float amax = fabsf(v);
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  float sc = __fdiv_rn(amax, 127.f);
  if (!(sc > 0.f)) sc = 1.f;
  qa[(long)r * DF_D + h] = (unsigned char)macaq_i8_code(v, sc);
  if (lane == 0) sa[(long)r * (DF_D >> 5) + b] = sc;
}

// 2. Fused silu_mul + per-32 symmetric int8 activation quant on merged `gu [M, 2 * ff_loc]`
// (`[0..ff_loc)` = gate, `[ff_loc..2*ff_loc)` = up). grid (M, ff_loc / 256), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_silu_q8(
    const float* __restrict__ gu, int ff_loc, unsigned char* __restrict__ qa,
    float* __restrict__ sa) {
  const int r = blockIdx.x;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int b = blockIdx.y * 8 + wave;
  const int col = b * 32 + lane;
  const float* row = gu + (long)r * (2 * ff_loc);
  const float g = row[col];
  const float u = row[ff_loc + col];
  const float v = (g / (1.0f + expf(-g))) * u;
  float amax = fabsf(v);
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  float sc = __fdiv_rn(amax, 127.f);
  if (!(sc > 0.f)) sc = 1.f;
  qa[(long)r * ff_loc + col] = (unsigned char)macaq_i8_code(v, sc);
  if (lane == 0) sa[(long)r * (ff_loc >> 5) + b] = sc;
}

// 3. Fused Q+K head RMSNorm + half-split RoPE in place on merged `qkv [M, ld]`
// (`0..hq_loc` = Q heads using `qn`, `hq_loc..hq_loc+kvh_loc` = K heads using `kn`).
// Uses precomputed `DF_INV_FREQ` + hardware `__sincosf` (eliminates FP64 pow/sin/cos).
// grid (M, hq_loc + kvh_loc), 64 lanes.
extern "C" __global__ __launch_bounds__(64) void qw4_df2_qkv_hnr(
    float* __restrict__ qkv, int ld, int hq_loc, const unsigned short* __restrict__ qn,
    const unsigned short* __restrict__ kn, const int* __restrict__ ppos, int div, float theta,
    float eps) {
  __shared__ float red[2];
  const int j = threadIdx.x;
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const unsigned short* gain = h < hq_loc ? qn : kn;
  float* p = qkv + (long)row * ld + (long)h * DF_HD;
  const float v1 = p[j], v2 = p[j + 64];
  float s = df_wsum32(v1 * v1 + v2 * v2);
  if ((j & 31) == 0) red[j >> 5] = s;
  __syncthreads();
  s = red[0] + red[1];
  const float r = 1.0f / sqrtf(s / 128.0f + eps);
  const float y1 = (v1 * r) * df_bf2f(gain[j]);
  const float y2 = (v2 * r) * df_bf2f(gain[j + 64]);
  const int pos_i = ppos[row / div] + row % div;
  const float ang = (float)((double)pos_i * (theta == 1e7f ? DF_INV_FREQ[j] : pow((double)theta, -(double)j / 64.0)));
  float sn, c;
  __sincosf(ang, &sn, &c);
  p[j] = y1 * c - y2 * sn;
  p[j + 64] = y2 * c + y1 * sn;
}

// 4. TP=2 bf16 context attention with 1 local KV head per rank (`kvh_loc = 1`, `hq_loc = 8`).
// Same signature as `qw4_df2_attn4_bf16` (`SIG_INK_DF2_ATTN`); `sstride` is in u16 elements
// (`WINDOW * 128 = 262,144` u16 = 512 KiB/slot/layer). grid (M, 8), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_attn4_bf16_kvh1(
    const float* __restrict__ q, int ldq, const unsigned short* __restrict__ kr,
    const unsigned short* __restrict__ vr, long sstride, const float* __restrict__ bk,
    const float* __restrict__ bv, int ldb, const int* __restrict__ ppos,
    const int* __restrict__ slots, float* __restrict__ o, int ldo, float scale) {
  __shared__ float4 qs[DF_HD / 4];
  __shared__ float sc[DF_MAXS];
  __shared__ float red[8];
  __shared__ float4 acc8[8][DF_HD / 4];
  const int row = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int sq = row >> 3, t = row & 7;
  const int p = ppos[sq];
  const long sb = (long)(slots ? slots[sq] : 0) * sstride;
  const int i = p + t;
  const int lo = max(0, i - (DF_W - 1));
  const int nctx = p - lo, S = nctx + 8;
  const float* bkr = bk + (long)(sq * 8) * ldb;
  const float* bvr = bv + (long)(sq * 8) * ldb;
  if (tid < DF_HD / 4) qs[tid] = ((const float4*)(q + (long)row * ldq + h * DF_HD))[tid];
  __syncthreads();
  float mx = -INFINITY;
  for (int j = tid; j < S; j += 256) {
    float d0 = 0.f, d1 = 0.f;
    if (j < nctx) {
      const uint4* k8 = (const uint4*)(kr + sb + (long)((lo + j) & (DF_W - 1)) * DF_HD);
#pragma unroll 8
      for (int e = 0; e < DF_HD / 8; ++e) {
        const uint4 w = k8[e];
        const float4 qa = qs[2 * e], qb = qs[2 * e + 1];
        d0 = d0 + qa.x * __uint_as_float(w.x << 16) + qa.y * __uint_as_float(w.x & 0xffff0000u) +
             qa.z * __uint_as_float(w.y << 16) + qa.w * __uint_as_float(w.y & 0xffff0000u);
        d1 = d1 + qb.x * __uint_as_float(w.z << 16) + qb.y * __uint_as_float(w.z & 0xffff0000u) +
             qb.z * __uint_as_float(w.w << 16) + qb.w * __uint_as_float(w.w & 0xffff0000u);
      }
    } else {
      const float4* k = (const float4*)(bkr + (long)(j - nctx) * ldb);
#pragma unroll 8
      for (int e = 0; e < DF_HD / 4; e += 2) {
        const float4 a = k[e], b = k[e + 1], qa = qs[e], qb = qs[e + 1];
        d0 = d0 + qa.x * a.x + qa.y * a.y + qa.z * a.z + qa.w * a.w;
        d1 = d1 + qb.x * b.x + qb.y * b.y + qb.z * b.z + qb.w * b.w;
      }
    }
    const float d = (d0 + d1) * scale;
    sc[j] = d;
    mx = fmaxf(mx, d);
  }
  mx = df_bmax256(mx, red);
  float sum = 0.f;
  for (int j = tid; j < S; j += 256) {
    const float e = expf(sc[j] - mx);
    sc[j] = e;
    sum = sum + e;
  }
  sum = df_bsum256(sum, red);
  __syncthreads();
  const int d4 = tid & 31, part = tid >> 5;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int j = part; j < S; j += 8) {
    float4 v;
    if (j < nctx) {
      const uint2 u = ((const uint2*)(vr + sb + (long)((lo + j) & (DF_W - 1)) * DF_HD))[d4];
      v = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                      __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    } else {
      v = ((const float4*)(bvr + (long)(j - nctx) * ldb))[d4];
    }
    const float w = sc[j];
    a.x = a.x + w * v.x;
    a.y = a.y + w * v.y;
    a.z = a.z + w * v.z;
    a.w = a.w + w * v.w;
  }
  acc8[part][d4] = a;
  __syncthreads();
  if (tid < DF_HD) {
    const float* f = (const float*)acc8;
    float r = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) r = r + f[s * DF_HD + tid];
    o[(long)row * ldo + h * DF_HD + tid] = r / sum;
  }
}

// 5. Fused 5-layer context K-norm + RoPE + bf16 K/V ring store for `kvh_loc = 1` per rank.
// `kv5`: `[M][DF_NL * 2 * DF_HD]` f32 (layer li: K at `li * 2 * 128`, V at `(li * 2 + 1) * 128`).
// `kn5`: `[DF_NL][DF_HD]` bf16. `kc_all` / `vc_all`: `[DF_NL][nslots][WINDOW][DF_HD]` bf16
// (`lstride` = u16 stride between layers, `sstride` = u16 stride between slots).
// grid (M, 5), 64 lanes.
extern "C" __global__ __launch_bounds__(64) void qw4_df2_hnr_ring5_bf16(
    const float* __restrict__ kv5, const unsigned short* __restrict__ kn5,
    unsigned short* __restrict__ kc_all, unsigned short* __restrict__ vc_all, long lstride,
    long sstride, const int* __restrict__ ppos, int div, const int* __restrict__ slots, float theta,
    float eps) {
  __shared__ float red[2];
  const int r = blockIdx.x;
  const int slot = slots ? slots[r] : 0;
  if (slot < 0) return;
  const int li = blockIdx.y;
  const int j = threadIdx.x;
  const int pos_i = ppos[r / div] + r % div;
  const float* kp = kv5 + (long)r * (DF_NL * 2 * DF_HD) + (long)(li * 2) * DF_HD;
  const float* vp = kp + DF_HD;
  const unsigned short* gain = kn5 + (long)li * DF_HD;
  const float v1 = kp[j], v2 = kp[j + 64];
  float s = df_wsum32(v1 * v1 + v2 * v2);
  if ((j & 31) == 0) red[j >> 5] = s;
  __syncthreads();
  s = red[0] + red[1];
  const float inv = 1.0f / sqrtf(s / 128.0f + eps);
  const float y1 = (v1 * inv) * df_bf2f(gain[j]);
  const float y2 = (v2 * inv) * df_bf2f(gain[j + 64]);
  const float ang = (float)((double)pos_i * (theta == 1e7f ? DF_INV_FREQ[j] : pow((double)theta, -(double)j / 64.0)));
  float sn, c;
  __sincosf(ang, &sn, &c);
  const float k1 = y1 * c - y2 * sn;
  const float k2 = y2 * c + y1 * sn;
  const long dst = (long)li * lstride + (long)slot * sstride + (long)(pos_i & (DF_W - 1)) * DF_HD;
  kc_all[dst + j] = df_f2bf_rne(k1);
  kc_all[dst + j + 64] = df_f2bf_rne(k2);
  vc_all[dst + j] = df_f2bf_rne(vp[j]);
  vc_all[dst + j + 64] = df_f2bf_rne(vp[j + 64]);
}

// 6. Symmetric fine-grained P2P AllReduce of `n_floats` (`n_floats % 4 == 0`) f32 values.
// Uses FIXED grid (16, 1, 1), 256 lanes so `ctr[0..15]` advance in strict lockstep across every
// batch size (b1..b8) and captured graph. Sums in deterministic rank order `(r0 + r1)`.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_ar_f32(
    const float* __restrict__ src, float* __restrict__ dst, float* __restrict__ peer_mb,
    const float* __restrict__ my_mb, unsigned* __restrict__ peer_flags,
    const unsigned* __restrict__ my_flags, unsigned* __restrict__ ctr, long slot_floats,
    int n_floats, int rank) {
  __shared__ unsigned s_seq;
  const int bx = blockIdx.x, tid = threadIdx.x;
  const unsigned seq = sar::take_seq(ctr, bx, &s_seq);
  const long slot_vec = (long)(seq & 1u) * (slot_floats >> 2);
  const int n_vec = n_floats >> 2;
  const float4* s4 = (const float4*)src;
  float4* p4 = (float4*)peer_mb + slot_vec;
  for (int i = bx * 256 + tid; i < n_vec; i += 16 * 256) p4[i] = s4[i];
  sar::drain_and_sync(3);
  if (tid == 0) sar::signal_wait(&peer_flags[bx], &my_flags[bx], seq);
  __syncthreads();
  sar::acquire_opt(1);
  const float4* m4 = (const float4*)my_mb + slot_vec;
  float4* d4 = (float4*)dst;
  for (int i = bx * 256 + tid; i < n_vec; i += 16 * 256) {
    const float4 a = s4[i], b = m4[i];
    if (rank == 0) {
      d4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    } else {
      d4[i] = make_float4(b.x + a.x, b.y + a.y, b.z + a.z, b.w + a.w);
    }
  }
}

// 7. Half-vocab bf16 top-16: scans `[rows, n]` bf16 logits (`ld % 4 == 0`, `n % 4 == 0`,
// vectorized `uint2` loads = 4 bf16/load) -> top-16 `(cand: i64 with + id_offset, unary: f32)`
// by `df_better` (value desc, id asc). grid (rows), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_top16_bf16(
    const unsigned short* __restrict__ lg, int ld, int n, int id_offset,
    long long* __restrict__ cand, float* __restrict__ unary) {
  // Store exact bf16 bits in LDS (`uint16_t` = 8 KiB vs 16 KiB f32) -> 24,640 B total (<32 KiB, 2 WGs/CU).
  __shared__ unsigned short sv[256 * 16];
  __shared__ int si[256 * 16];
  __shared__ float rv[8];
  __shared__ int ri[8];
  const int tid = threadIdx.x;
  const uint2* x4 = (const uint2*)(lg + (long)blockIdx.x * ld);
  const int n4 = n >> 2;
  float tv[16];
  int ti[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    tv[j] = -INFINITY;
    ti[j] = 0x7fffffff;
  }
  float mv = -INFINITY;
  int mi = 0x7fffffff, ms = 0;
  for (int q = tid; q < n4; q += 256) {
    const uint2 u = x4[q];
    const float vals[4] = {
        __uint_as_float(u.x << 16),
        __uint_as_float(u.x & 0xffff0000u),
        __uint_as_float(u.y << 16),
        __uint_as_float(u.y & 0xffff0000u),
    };
    const int base_id = q * 4;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = vals[e];
      const int id = base_id + e;
      if (df_better(v, id, mv, mi)) {
        tv[ms] = v;
        ti[ms] = id;
        mv = tv[0];
        mi = ti[0];
        ms = 0;
#pragma unroll
        for (int j = 1; j < 16; ++j) {
          if (df_better(mv, mi, tv[j], ti[j])) {
            mv = tv[j];
            mi = ti[j];
            ms = j;
          }
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    sv[tid * 16 + j] = (unsigned short)(__float_as_uint(tv[j]) >> 16);
    si[tid * 16 + j] = ti[j];
  }
  __syncthreads();
  const int lane = tid & 31, w = tid >> 5;
  for (int round = 0; round < 16; ++round) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bs = -1;
    for (int j = 0; j < 16; ++j) {
      const int idx = tid * 16 + j;
      const float sv_f = __uint_as_float((unsigned)sv[idx] << 16);
      if (si[idx] != 0x7fffffff && df_better(sv_f, si[idx], bv, bi)) {
        bv = sv_f;
        bi = si[idx];
        bs = idx;
      }
    }
    float cv = bv;
    int ci = bi;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(cv, o, 32);
      const int oi = __shfl_xor(ci, o, 32);
      if (df_better(ov, oi, cv, ci)) {
        cv = ov;
        ci = oi;
      }
    }
    if (lane == 0) {
      rv[w] = cv;
      ri[w] = ci;
    }
    __syncthreads();
    float gv = rv[0];
    int gi = ri[0];
    for (int k = 1; k < 8; ++k) {
      if (df_better(rv[k], ri[k], gv, gi)) {
        gv = rv[k];
        gi = ri[k];
      }
    }
    if (bs >= 0 && bi == gi) si[bs] = 0x7fffffff;
    if (tid == 0) {
      const long o = (long)blockIdx.x * 16 + round;
      cand[o] = (long long)(gi + id_offset);
      unary[o] = gv;
    }
    __syncthreads();
  }
}

// 8. Rank 1 -> Rank 0 P2P push of `[rows][16]` local top-16 into Rank 0's fine-grained mailbox
// slot `seq & 1` + system release on `peer_flags[64]`. grid (1), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_top16_p2p_send(
    const long long* __restrict__ cand, const float* __restrict__ unary,
    long long* __restrict__ peer_cand, float* __restrict__ peer_unary,
    unsigned* __restrict__ peer_flags, unsigned* __restrict__ ctr, int rows, int slot_rows) {
  __shared__ unsigned s_seq;
  const int tid = threadIdx.x;
  const unsigned seq = sar::take_seq(ctr, 64, &s_seq);
  const long off = (long)(seq & 1u) * (long)slot_rows * 16;
  const int n = rows * 16;
  for (int i = tid; i < n; i += 256) {
    peer_cand[off + i] = cand[i];
    peer_unary[off + i] = unary[i];
  }
  sar::drain_and_sync(3);
  if (tid == 0) sar::flag_release(&peer_flags[64], seq);
}

// 9. Rank 0 waits on `my_flags[64] >= seq`, then merges Rank 0's 16 + Rank 1's 16 (32 candidates =
// 1 per lane in wave32!) per row into the global top-16 `(cand_out, unary_out)`. grid (1), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_top16_p2p_merge(
    const long long* __restrict__ cand0, const float* __restrict__ unary0,
    const long long* __restrict__ peer_cand, const float* __restrict__ peer_unary,
    const unsigned* __restrict__ my_flags, unsigned* __restrict__ ctr,
    long long* __restrict__ cand_out, float* __restrict__ unary_out, int rows, int slot_rows) {
  __shared__ unsigned s_seq;
  const int tid = threadIdx.x;
  const unsigned seq = sar::take_seq(ctr, 64, &s_seq);
  if (tid == 0) {
    unsigned long long z = 0;
    while (sar::flag_acquire(&my_flags[64]) < seq) {
      if (++z > SABER_AR_SPIN_MAX) __builtin_trap();
    }
  }
  __syncthreads();
  // FineGrained IPC memory is uncached/coherent on gfx1201 (saber_gfx1201.toml acq = 0)
  const long off = (long)(seq & 1u) * (long)slot_rows * 16;
  const int wave = tid >> 5, lane = tid & 31;
  for (int r = wave; r < rows; r += 8) {
    const long base = (long)r * 16;
    float v = lane < 16 ? unary0[base + lane] : peer_unary[off + base + (lane - 16)];
    int id = lane < 16 ? (int)cand0[base + lane] : (int)peer_cand[off + base + (lane - 16)];
    for (int round = 0; round < 16; ++round) {
      float cv = v;
      int ci = id;
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(cv, o, 32);
        const int oi = __shfl_xor(ci, o, 32);
        if (df_better(ov, oi, cv, ci)) {
          cv = ov;
          ci = oi;
        }
      }
      if (lane == 0) {
        cand_out[base + round] = (long long)ci;
        unary_out[base + round] = cv;
      }
      if (id == ci) {
        v = -INFINITY;
        id = 0x7fffffff;
      }
    }
  }
}

// 10. QW4-DF2 Phase 2 (WS-4b): symmetric fine-grained P2P AllReduce transmitting bf16 over PCIe
// (2x less P2P bandwidth than f32 at b8: 256 KB vs 512 KB). Register-caches packed bf16 words
// across the spin (no double src read / double conversion) and drops redundant acquire_opt(1) on
// FineGrained IPC. Fixed grid (16, 1, 1), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_ar_bf16(
    const float* __restrict__ src, float* __restrict__ dst, unsigned int* __restrict__ peer_mb,
    const unsigned int* __restrict__ my_mb, unsigned* __restrict__ peer_flags,
    const unsigned* __restrict__ my_flags, unsigned* __restrict__ ctr, long slot_u32, int n_floats,
    int rank) {
  __shared__ unsigned s_seq;
  const int bx = blockIdx.x, tid = threadIdx.x;
  const unsigned seq = sar::take_seq(ctr, bx, &s_seq);
  const long slot_vec = (long)(seq & 1u) * (slot_u32 >> 2);
  const int n_vec = n_floats >> 3;
  const float4* s4 = (const float4*)src;
  uint4* p4 = (uint4*)peer_mb + slot_vec;
  uint4 c0 = {}, c1 = {}, c2 = {}, c3 = {};
  int nc = 0;
  for (int i = bx * 256 + tid; i < n_vec; i += 16 * 256) {
    const float4 a0 = s4[2 * i], a1 = s4[2 * i + 1];
    const uint4 pk = make_uint4(
        (unsigned)df_f2bf_rne(a0.x) | ((unsigned)df_f2bf_rne(a0.y) << 16),
        (unsigned)df_f2bf_rne(a0.z) | ((unsigned)df_f2bf_rne(a0.w) << 16),
        (unsigned)df_f2bf_rne(a1.x) | ((unsigned)df_f2bf_rne(a1.y) << 16),
        (unsigned)df_f2bf_rne(a1.z) | ((unsigned)df_f2bf_rne(a1.w) << 16));
    p4[i] = pk;
    if (nc == 0) c0 = pk;
    else if (nc == 1) c1 = pk;
    else if (nc == 2) c2 = pk;
    else if (nc == 3) c3 = pk;
    ++nc;
  }
  sar::drain_and_sync(3);
  if (tid == 0) sar::signal_wait(&peer_flags[bx], &my_flags[bx], seq);
  __syncthreads();
  const uint4* m4 = (const uint4*)my_mb + slot_vec;
  float4* d4 = (float4*)dst;
  int ci = 0;
  for (int i = bx * 256 + tid; i < n_vec; i += 16 * 256) {
    uint4 pk;
    if (ci == 0) {
      pk = c0;
    } else if (ci == 1) {
      pk = c1;
    } else if (ci == 2) {
      pk = c2;
    } else if (ci == 3) {
      pk = c3;
    } else {
      const float4 a0r = s4[2 * i], a1r = s4[2 * i + 1];
      pk = make_uint4(
          (unsigned)df_f2bf_rne(a0r.x) | ((unsigned)df_f2bf_rne(a0r.y) << 16),
          (unsigned)df_f2bf_rne(a0r.z) | ((unsigned)df_f2bf_rne(a0r.w) << 16),
          (unsigned)df_f2bf_rne(a1r.x) | ((unsigned)df_f2bf_rne(a1r.y) << 16),
          (unsigned)df_f2bf_rne(a1r.z) | ((unsigned)df_f2bf_rne(a1r.w) << 16));
    }
    ++ci;
    const float4 a0 = make_float4(__uint_as_float(pk.x << 16), __uint_as_float(pk.x & 0xffff0000u),
                                  __uint_as_float(pk.y << 16), __uint_as_float(pk.y & 0xffff0000u));
    const float4 a1 = make_float4(__uint_as_float(pk.z << 16), __uint_as_float(pk.z & 0xffff0000u),
                                  __uint_as_float(pk.w << 16), __uint_as_float(pk.w & 0xffff0000u));
    const uint4 u = m4[i];
    const float4 b0 = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                                  __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    const float4 b1 = make_float4(__uint_as_float(u.z << 16), __uint_as_float(u.z & 0xffff0000u),
                                  __uint_as_float(u.w << 16), __uint_as_float(u.w & 0xffff0000u));
    if (rank == 0) {
      d4[2 * i] = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
      d4[2 * i + 1] = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
    } else {
      d4[2 * i] = make_float4(b0.x + a0.x, b0.y + a0.y, b0.z + a0.z, b0.w + a0.w);
      d4[2 * i + 1] = make_float4(b1.x + a1.x, b1.y + a1.y, b1.z + a1.z, b1.w + a1.w);
    }
  }
}

// 10b. Lossless fused BF16 P2P AllReduce + 2-tap conv(side=1, acc=1) into `hres` + optional next
// RMSNorm into `out` (when `gain != nullptr`). Removes ALL 10 standalone `qw4_df2_ar_bf16`
// launches and `[M, 2048]` f32 `self.t` write+read roundtrips per drafter round.
// grid (M, 1, 1), 256 lanes (each lane owns 8 contiguous floats = 1 uint4 bf16 word).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_ar_conv_rms(
    const float* __restrict__ src, unsigned int* __restrict__ peer_mb,
    const unsigned int* __restrict__ my_mb, unsigned* __restrict__ peer_flags,
    const unsigned* __restrict__ my_flags, unsigned* __restrict__ ctr, long slot_u32, int rank,
    const float* __restrict__ cf, const unsigned short* __restrict__ base,
    float* __restrict__ hres, const unsigned short* __restrict__ gain, float* __restrict__ out,
    float eps) {
  __shared__ unsigned s_seq;
  __shared__ float red[8];
  const int r = blockIdx.x, t = r & 7, tid = threadIdx.x;
  const unsigned seq = sar::take_seq(ctr, r, &s_seq);
  const long slot_vec = (long)(seq & 1u) * (slot_u32 >> 2);
  const long r_vec = (long)r * 256 + tid;
  const float4* s4 = (const float4*)src;
  const float4 a0 = s4[2 * r_vec], a1 = s4[2 * r_vec + 1];
  const uint4 pk = make_uint4(
      (unsigned)df_f2bf_rne(a0.x) | ((unsigned)df_f2bf_rne(a0.y) << 16),
      (unsigned)df_f2bf_rne(a0.z) | ((unsigned)df_f2bf_rne(a0.w) << 16),
      (unsigned)df_f2bf_rne(a1.x) | ((unsigned)df_f2bf_rne(a1.y) << 16),
      (unsigned)df_f2bf_rne(a1.z) | ((unsigned)df_f2bf_rne(a1.w) << 16));
  uint4* p4 = (uint4*)peer_mb + slot_vec;
  p4[r_vec] = pk;
  sar::drain_and_sync(3);
  if (tid == 0) {
    sar::signal_wait(&peer_flags[r], &my_flags[r], seq);
    if (t >= 1) {
      unsigned long long z = 0;
      while (sar::flag_acquire(&my_flags[r - 1]) < seq) {
        if (++z > SABER_AR_SPIN_MAX) __builtin_trap();
      }
    }
  }
  __syncthreads();
  const uint4* m4 = (const uint4*)my_mb + slot_vec;
  const uint4 u = m4[r_vec];
  float xr[8];
  {
    const float al[8] = {
        __uint_as_float(pk.x << 16), __uint_as_float(pk.x & 0xffff0000u),
        __uint_as_float(pk.y << 16), __uint_as_float(pk.y & 0xffff0000u),
        __uint_as_float(pk.z << 16), __uint_as_float(pk.z & 0xffff0000u),
        __uint_as_float(pk.w << 16), __uint_as_float(pk.w & 0xffff0000u)};
    const float bl[8] = {
        __uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
        __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u),
        __uint_as_float(u.z << 16), __uint_as_float(u.z & 0xffff0000u),
        __uint_as_float(u.w << 16), __uint_as_float(u.w & 0xffff0000u)};
    if (rank == 0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) xr[e] = al[e] + bl[e];
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) xr[e] = bl[e] + al[e];
    }
  }
  float xr1[8];
  if (t >= 1) {
    const long p_vec = r_vec - 256;
    const float4 pa0 = s4[2 * p_vec], pa1 = s4[2 * p_vec + 1];
    const uint4 pu = m4[p_vec];
    const float al[8] = {
        df_bf2f(df_f2bf_rne(pa0.x)), df_bf2f(df_f2bf_rne(pa0.y)),
        df_bf2f(df_f2bf_rne(pa0.z)), df_bf2f(df_f2bf_rne(pa0.w)),
        df_bf2f(df_f2bf_rne(pa1.x)), df_bf2f(df_f2bf_rne(pa1.y)),
        df_bf2f(df_f2bf_rne(pa1.z)), df_bf2f(df_f2bf_rne(pa1.w))};
    const float bl[8] = {
        __uint_as_float(pu.x << 16), __uint_as_float(pu.x & 0xffff0000u),
        __uint_as_float(pu.y << 16), __uint_as_float(pu.y & 0xffff0000u),
        __uint_as_float(pu.z << 16), __uint_as_float(pu.z & 0xffff0000u),
        __uint_as_float(pu.w << 16), __uint_as_float(pu.w & 0xffff0000u)};
    if (rank == 0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) xr1[e] = al[e] + bl[e];
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) xr1[e] = bl[e] + al[e];
    }
  }
  const float* c = cf + (long)r * DF_CP + 2 * DF_G;
  const int h0 = tid * 8;
  const int g = tid >> 1;  // 8 contiguous elements sit inside one 16-elem group
  const float c0 = c[g];
  const float c1 = (t >= 1) ? c[DF_G + g] : 0.f;
  float* hr = hres + (long)r * DF_D + h0;
  float vals[8];
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int h = h0 + e;
    const float k0 = df_bf2f(base[2 * DF_D + h]) + c0;
    float v = k0 * xr[e];
    if (t >= 1) {
      const float k1 = df_bf2f(base[3 * DF_D + h]) + c1;
      v = v + k1 * xr1[e];
    }
    const float nv = hr[e] + v;
    hr[e] = nv;
    vals[e] = nv;
    ss = ss + nv * nv;
  }
  if (gain != nullptr) {
    const float inv = 1.0f / sqrtf(df_bsum256(ss, red) / (float)DF_D + eps);
    float* o = out + (long)r * DF_D + h0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      o[e] = (vals[e] * inv) * df_bf2f(gain[h0 + e]);
    }
  }
}

// 11. QW4-DF2 Phase 2 (WS-4b): 16-row bf16 GEMV for batched `kpa`/`kpm` (`M >= 16`, `K % 512 == 0`):
// each workgroup computes 4 columns x up to 16 rows (2 waves per column splitting K in half), cutting
// DRAM weight reads 2x vs `qw4_df2_mv_ks` while maintaining full CU occupancy at `N = 512, M = 64`.
// grid (ceil(N / 4), ceil(M / 16)), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_mv_bf16_m16(
    const float* __restrict__ x, int ldx, const unsigned short* __restrict__ w, int K,
    float* __restrict__ out, int ldo, int M, int N) {
  __shared__ float red[8][16];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col = wave >> 1, ks = wave & 1;
  const int n = blockIdx.x * 4 + col;
  const int r0 = blockIdx.y * 16;
  const int nr = min(16, M - r0);
  float acc[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) acc[r] = 0.f;
  if (n < N) {
    const unsigned short* wr = w + (long)n * K;
    const int k0 = ks * (K >> 1), k1 = k0 + (K >> 1);
    for (int k = k0 + lane * 8; k < k1; k += 256) {
      const uint4 wv = *(const uint4*)(wr + k);
      float wf[8];
      wf[0] = __uint_as_float(wv.x << 16);
      wf[1] = __uint_as_float(wv.x & 0xffff0000u);
      wf[2] = __uint_as_float(wv.y << 16);
      wf[3] = __uint_as_float(wv.y & 0xffff0000u);
      wf[4] = __uint_as_float(wv.z << 16);
      wf[5] = __uint_as_float(wv.z & 0xffff0000u);
      wf[6] = __uint_as_float(wv.w << 16);
      wf[7] = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        if (r < nr) {
          const float4* xp = (const float4*)(x + (long)(r0 + r) * ldx + k);
          const float4 a = xp[0], b = xp[1];
          float s = acc[r];
          s = s + a.x * wf[0] + a.y * wf[1] + a.z * wf[2] + a.w * wf[3];
          s = s + b.x * wf[4] + b.y * wf[5] + b.z * wf[6] + b.w * wf[7];
          acc[r] = s;
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const float v = df_wsum32(acc[r]);
    if (lane == 0) red[wave][r] = v;
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    const int c = threadIdx.x >> 4, r = threadIdx.x & 15, nn = blockIdx.x * 4 + c;
    if (nn < N && r < nr) out[(long)(r0 + r) * ldo + nn] = red[c * 2][r] + red[c * 2 + 1][r];
  }
}

// 12. QW4-DF2 Phase 2 (WS-5): `--spec-couple on` coupled Gumbel-Max DFlash2 walk (exact same
// `SeededNoise` splitmix64 + `-ln(u)` exponential race as `flashnext_couple.hip` / `couple.rs`).
// When `couple[s * 5 + 3] == 0` (greedy request), executes the exact greedy `qw4_df2_walk`.
// grid (B), 32 lanes (lane c < 16 = candidate c).
__device__ __forceinline__ unsigned long long df_fnc_mix(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ull;
  unsigned long long z = x;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

__device__ __forceinline__ float df_fnc_noise(unsigned long long key, unsigned id) {
  const unsigned long long bits = df_fnc_mix(key ^ df_fnc_mix((unsigned long long)id));
  const double u = (double)((bits >> 11) + 1ull) * __longlong_as_double(0x3ca0000000000000ll);
  return (float)(-log(u));
}

extern "C" __global__ __launch_bounds__(32) void qw4_df2_walk_couple(
    const float* __restrict__ scores, const long long* __restrict__ cand, int k, float cap,
    const unsigned* __restrict__ couple, int* __restrict__ ptoks, int pstride) {
  const int s = blockIdx.x, lane = threadIdx.x;
  const unsigned lo = couple[s * 5 + 0];
  const unsigned hi = couple[s * 5 + 1];
  const unsigned p1 = couple[s * 5 + 2];
  const unsigned invt_bits = couple[s * 5 + 3];
  const unsigned tk = couple[s * 5 + 4];
  const unsigned long long base = ((unsigned long long)hi << 32) | (unsigned long long)lo;
  const float invt = __uint_as_float(invt_bits);
  int pred = 0;
  for (int j = 0; j < k; ++j) {
    const long row = (long)s * k + j;
    const float raw = lane < 16 ? scores[(row * 16 + pred) * 16 + lane] : -INFINITY;
    const float sv = lane < 16 ? cap * tanhf(raw / cap) : -INFINITY;
    const int id = lane < 16 ? (int)cand[row * 16 + lane] : 0x7fffffff;
    // Softmax top-1 prob (diagnostic / het verify confidence in ptoks[9..15])
    float mx = sv;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    float ex = lane < 16 ? expf(sv - mx) : 0.f;
    float sum = ex;
    for (int o = 16; o > 0; o >>= 1) sum = sum + __shfl_xor(sum, o, 32);
    float key_v = sv;
    if (invt_bits != 0u && lane < 16) {
      bool allow = true;
      if (tk != 0u && tk < 16u) {
        int rnk = 0;
        for (int c = 0; c < 16; ++c) {
          const float ov = __shfl(sv, c, 32);
          const int oi = __shfl(id, c, 32);
          if (df_better(ov, oi, sv, id)) ++rnk;
        }
        allow = (unsigned)rnk < tk;
      }
      if (allow) {
        const unsigned long long key =
            base ^ df_fnc_mix((unsigned long long)(p1 + (unsigned)j) * 0x00FF51AFD7ED558Dull);
        const float e = df_fnc_noise(key, (unsigned)id);
        key_v = sv * invt - __logf(e);
      } else {
        key_v = -INFINITY;
      }
    }
    float bv = key_v;
    int bi = id, bc = lane;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int oi = __shfl_xor(bi, o, 32);
      const int oc = __shfl_xor(bc, o, 32);
      if (df_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bc = oc;
      }
    }
    const float p_win = __shfl(ex, bc, 32) / sum;
    if (lane == 0) {
      ptoks[s * pstride + 1 + j] = bi;
      ptoks[s * pstride + 9 + j] = __float_as_int(p_win);
    }
    pred = bc;
  }
}

// 13-14. QW4-DF2 Phase 2b (WS-4c): Multi-M-tile W8A8 WMMA GEMM (`mt2` for 17<=M<=32, `mt4` for
// 33<=M<=64). Loads each weight tile `[16, 128]` + scales ONCE and reuses across 2 or 4 M-tiles
// (2x / 4x less weight DRAM bandwidth at b4..b8) with `kw = 8` waves (256 threads) and 7 KiB LDS.
// Exact same ABI (`SIG_INK_DF2_I8_W8`) and numerical law as `qw4_df2_i8_w8` / `qw4_df2_i8_w8m`.
typedef int df2_i8v2 __attribute__((ext_vector_type(2)));
typedef int df2_i8v4 __attribute__((ext_vector_type(4)));
typedef int df2_i8v8 __attribute__((ext_vector_type(8)));
typedef unsigned df2_u8v2 __attribute__((ext_vector_type(2)));
typedef float df2_f8v4 __attribute__((ext_vector_type(4)));

template <int MT>
__device__ __forceinline__ void qw4_df2_i8_w8_mt_impl(
    const unsigned char* __restrict__ qa, const float* __restrict__ sa,
    const unsigned char* __restrict__ w, int ldw, const unsigned short* __restrict__ sc, int ldsc,
    float* __restrict__ c, int ldc, int M, int N, int K, int acc) {
#pragma clang fp contract(off)
  __shared__ float red[7 * 32 * 8];
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int kw = blockDim.x >> 5;  // 8
  const int n0 = blockIdx.x * 16;
  const int mt0 = blockIdx.y * MT;
  const int l16 = lane & 15, h = lane >> 4;
  const int nb = K >> 5;
  const unsigned char* wp = w + (long)min(n0 + l16, N - 1) * ldw + 16 * h;
  const unsigned short* scp[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) scp[e] = sc + (long)min(n0 + 8 * h + e, N - 1) * ldsc;
  const unsigned char* ap[MT];
  const float* sap[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) {
    const int m = min((mt0 + t) * 16 + l16, M - 1);
    ap[t] = qa + (long)m * K + 16 * h;
    sap[t] = sa + (long)m * nb;
  }
  float f[MT][8];
#pragma unroll
  for (int t = 0; t < MT; ++t) {
#pragma unroll
    for (int e = 0; e < 8; ++e) f[t][e] = 0.f;
  }
  const int per = (K >> 7) / kw;
  const int g0 = wave * per;
  for (int g = 0; g < per; ++g) {
    const int grp = g0 + g;
    df2_u8v2 swv[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) swv[e] = *(const df2_u8v2*)(scp[e] + grp * 4);
    df2_f8v4 sav[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) sav[t] = *(const df2_f8v4*)(sap[t] + grp * 4);
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
      const df2_i8v4 wv = *(const df2_i8v4*)(wp + grp * 128 + 32 * j);
      float sw_j[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const unsigned d = swv[e][j >> 1];
        sw_j[e] = __builtin_bit_cast(float, (j & 1) ? (d & 0xFFFF0000u) : (d << 16));
      }
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const df2_i8v4 av = *(const df2_i8v4*)(ap[t] + grp * 128 + 32 * j);
        df2_i8v8 z = {0, 0, 0, 0, 0, 0, 0, 0};
        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, wv.xy, true, av.xy, z, false);
        z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, wv.zw, true, av.zw, z, false);
        const float sa_j = sav[t][j];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float s = sa_j * sw_j[e];
          f[t][e] = f[t][e] + (float)z[e] * s;
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < MT; ++t) {
    if (wave > 0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) red[((wave - 1) * 32 + lane) * 8 + e] = f[t][e];
    }
    __syncthreads();
    if (wave == 0) {
      for (int v = 0; v < kw - 1; ++v) {
#pragma unroll
        for (int e = 0; e < 8; ++e) f[t][e] = f[t][e] + red[(v * 32 + lane) * 8 + e];
      }
      const int mo = (mt0 + t) * 16 + l16;
      if (mo < M) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int n = n0 + 8 * h + e;
          if (n < N) {
            float* o = c + (long)mo * ldc + n;
            *o = acc ? *o + f[t][e] : f[t][e];
          }
        }
      }
    }
    if (t + 1 < MT) __syncthreads();
  }
}

extern "C" __global__ __launch_bounds__(256) void qw4_df2_i8_w8_mt2(
    const unsigned char* __restrict__ qa, const float* __restrict__ sa,
    const unsigned char* __restrict__ w, int ldw, const unsigned short* __restrict__ sc, int ldsc,
    float* __restrict__ c, int ldc, int M, int N, int K, int acc) {
  qw4_df2_i8_w8_mt_impl<2>(qa, sa, w, ldw, sc, ldsc, c, ldc, M, N, K, acc);
}

extern "C" __global__ __launch_bounds__(256) void qw4_df2_i8_w8_mt4(
    const unsigned char* __restrict__ qa, const float* __restrict__ sa,
    const unsigned char* __restrict__ w, int ldw, const unsigned short* __restrict__ sc, int ldsc,
    float* __restrict__ c, int ldc, int M, int N, int K, int acc) {
  qw4_df2_i8_w8_mt_impl<4>(qa, sa, w, ldw, sc, ldsc, c, ldc, M, N, K, acc);
}

// 15. QW4-DF2 Phase 2b (WS-4c): Fused conv(side=1, acc=1) into `hres` + next RMSNorm into `out`.
// Bit-identical to `qw4_df2_conv(side=1, acc=1)` followed by `qw4_df2_rms`; removes 9 launches and
// 9 full `hres` read/write passes per drafter round. grid (M, 1, 1), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_conv_rms(
    const float* __restrict__ x, const float* __restrict__ cf,
    const unsigned short* __restrict__ base, float* __restrict__ hres,
    const unsigned short* __restrict__ gain, float* __restrict__ out, float eps) {
  __shared__ float red[8];
  const int r = blockIdx.x, t = r & 7, tid = threadIdx.x;
  const float* c = cf + (long)r * DF_CP + 2 * DF_G;
  const float* xr = x + (long)r * DF_D;
  const float* xr1 = (t >= 1) ? (x + (long)(r - 1) * DF_D) : nullptr;
  float* hr = hres + (long)r * DF_D;
  float vals[8];
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int h = tid + e * 256;
    const int g = h >> 4;
    const float k0 = df_bf2f(base[2 * DF_D + h]) + c[g];
    float v = k0 * xr[h];
    if (t >= 1) {
      const float k1 = df_bf2f(base[3 * DF_D + h]) + c[DF_G + g];
      v = v + k1 * xr1[h];
    }
    const float nv = hr[h] + v;
    hr[h] = nv;
    vals[e] = nv;
    ss = ss + nv * nv;
  }
  if (gain != nullptr && out != nullptr) {
    const float inv = 1.0f / sqrtf(df_bsum256(ss, red) / (float)DF_D + eps);
    float* o = out + (long)r * DF_D;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int h = tid + e * 256;
      o[h] = (vals[e] * inv) * df_bf2f(gain[h]);
    }
  }
}

// 16. QW4-DF2 Phase 2b (WS-4c): 32-row bf16 GEMV for batched `kpa`/`kpm` (`M >= 32`, `K % 512 == 0`):
// each workgroup computes 4 columns x up to 32 rows (2 waves per column splitting K in half), cutting
// DRAM weight reads 2x further vs `qw4_df2_mv_bf16_m16` (4x vs `qw4_df2_mv_ks`) at `M = 64`.
// grid (ceil(N / 4), ceil(M / 32)), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_mv_bf16_m32(
    const float* __restrict__ x, int ldx, const unsigned short* __restrict__ w, int K,
    float* __restrict__ out, int ldo, int M, int N) {
  __shared__ float red[8][32];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col = wave >> 1, ks = wave & 1;
  const int n = blockIdx.x * 4 + col;
  const int r0 = blockIdx.y * 32;
  const int nr = min(32, M - r0);
  float acc[32];
#pragma unroll
  for (int r = 0; r < 32; ++r) acc[r] = 0.f;
  if (n < N) {
    const unsigned short* wr = w + (long)n * K;
    const int k0 = ks * (K >> 1), k1 = k0 + (K >> 1);
    for (int k = k0 + lane * 8; k < k1; k += 256) {
      const uint4 wv = *(const uint4*)(wr + k);
      float wf[8];
      wf[0] = __uint_as_float(wv.x << 16);
      wf[1] = __uint_as_float(wv.x & 0xffff0000u);
      wf[2] = __uint_as_float(wv.y << 16);
      wf[3] = __uint_as_float(wv.y & 0xffff0000u);
      wf[4] = __uint_as_float(wv.z << 16);
      wf[5] = __uint_as_float(wv.z & 0xffff0000u);
      wf[6] = __uint_as_float(wv.w << 16);
      wf[7] = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
      for (int r = 0; r < 32; ++r) {
        if (r < nr) {
          const float4* xp = (const float4*)(x + (long)(r0 + r) * ldx + k);
          const float4 a = xp[0], b = xp[1];
          float s = acc[r];
          s = s + a.x * wf[0] + a.y * wf[1] + a.z * wf[2] + a.w * wf[3];
          s = s + b.x * wf[4] + b.y * wf[5] + b.z * wf[6] + b.w * wf[7];
          acc[r] = s;
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 32; ++r) {
    const float v = df_wsum32(acc[r]);
    if (lane == 0) red[wave][r] = v;
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    const int c = threadIdx.x >> 5, r = threadIdx.x & 31, nn = blockIdx.x * 4 + c;
    if (nn < N && r < nr) out[(long)(r0 + r) * ldo + nn] = red[c * 2][r] + red[c * 2 + 1][r];
  }
}

// 17-18. QW4-DF2 Phase 2c: Hardware bf16 WMMA projection for `kpa`/`kpm`/`hp` (`M x K` f32 ->
// `M x N` f32 against `[N, K]` bf16 weights). Replaces scalar FMA (`0.48 ms` -> `~0.08 ms`).
// Exact same ABI as `qw4_df2_mv_bf16` (`SIG_QW4_DF2_MV_BF16`).
typedef __bf16 df2_bf16x8 __attribute__((ext_vector_type(8)));
typedef float df2_f32x8 __attribute__((ext_vector_type(8)));

template <int MT>
__device__ __forceinline__ void qw4_df2_mvp_wmma_impl(
    const float* __restrict__ x, int ldx, const unsigned short* __restrict__ w, int K,
    float* __restrict__ out, int ldo, int M, int N) {
  __shared__ float red[15 * 32 * 8];
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int kw = blockDim.x >> 5;  // 16
  const int n0 = blockIdx.x * 16;
  const int mt0 = blockIdx.y * MT;
  const int l16 = lane & 15, h = lane >> 4;
  const int nrow = min(n0 + l16, N - 1);
  const __bf16* wp = (const __bf16*)(w + (long)nrow * K + h * 8);
  const float* xp[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) {
    const int mrow = min((mt0 + t) * 16 + l16, M - 1);
    xp[t] = x + (long)mrow * ldx + h * 8;
  }
  df2_f32x8 acc[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) {
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[t][e] = 0.f;
  }
  const int ksteps = K >> 4;
  const int per = ksteps / kw;
  const int ks0 = wave * per;
  for (int s = 0; s < per; ++s) {
    const int ks = ks0 + s;
    const df2_bf16x8 wb = *(const df2_bf16x8*)(wp + ks * 16);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const float4 a0 = *(const float4*)(xp[t] + ks * 16);
      const float4 a1 = *(const float4*)(xp[t] + ks * 16 + 4);
      df2_bf16x8 ab;
      ab[0] = (__bf16)a0.x;
      ab[1] = (__bf16)a0.y;
      ab[2] = (__bf16)a0.z;
      ab[3] = (__bf16)a0.w;
      ab[4] = (__bf16)a1.x;
      ab[5] = (__bf16)a1.y;
      ab[6] = (__bf16)a1.z;
      ab[7] = (__bf16)a1.w;
      acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ab, wb, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < MT; ++t) {
    if (wave > 0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) red[((wave - 1) * 32 + lane) * 8 + e] = acc[t][e];
    }
    __syncthreads();
    if (wave == 0) {
      for (int v = 0; v < kw - 1; ++v) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[t][e] = acc[t][e] + red[(v * 32 + lane) * 8 + e];
      }
      const int col = n0 + l16;
      if (col < N) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = (mt0 + t) * 16 + h * 8 + e;
          if (r < M) out[(long)r * ldo + col] = acc[t][e];
        }
      }
    }
    if (t + 1 < MT) __syncthreads();
  }
}

extern "C" __global__ __launch_bounds__(512) void qw4_df2_mvp_wmma_m1(
    const float* __restrict__ x, int ldx, const unsigned short* __restrict__ w, int K,
    float* __restrict__ out, int ldo, int M, int N) {
  qw4_df2_mvp_wmma_impl<1>(x, ldx, w, K, out, ldo, M, N);
}

extern "C" __global__ __launch_bounds__(512) void qw4_df2_mvp_wmma_m4(
    const float* __restrict__ x, int ldx, const unsigned short* __restrict__ w, int K,
    float* __restrict__ out, int ldo, int M, int N) {
  qw4_df2_mvp_wmma_impl<4>(x, ldx, w, K, out, ldo, M, N);
}

// 19-20. QW4-DF2 Phase 2c: 8-way split-vocab parallel top-16 over half-vocab bf16 logits (saturates
// all 64 CUs at b1..b8; bit-exact with `qw4_df2_top16_bf16`, 5-8x faster).
// Stage 1: grid (rows, 8), 256 lanes -> writes `[rows, 8, 16]` candidates into `(cand_s1, unary_s1)`.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_top16_bf16_s1(
    const unsigned short* __restrict__ lg, int ld, int n, int id_offset,
    long long* __restrict__ cand_s1, float* __restrict__ unary_s1) {
  // Store exact bf16 bits in LDS -> 24,640 B total (<32 KiB, 2 WGs/CU).
  __shared__ unsigned short sv16[256 * 16];
  __shared__ int si16[256 * 16];
  __shared__ float rv[8];
  __shared__ int ri[8];
  const int tid = threadIdx.x;
  const int row = blockIdx.x, chunk = blockIdx.y;
  const int n4 = n >> 2;
  const int c4 = (n4 + 7) >> 3;
  const int q0 = chunk * c4;
  const int q1 = min(q0 + c4, n4);
  const uint2* x4 = (const uint2*)(lg + (long)row * ld);
  float tv[16];
  int ti[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    tv[j] = -INFINITY;
    ti[j] = 0x7fffffff;
  }
  float mv = -INFINITY;
  int mi = 0x7fffffff, ms = 0;
  for (int q = q0 + tid; q < q1; q += 256) {
    const uint2 u = x4[q];
    const float vals[4] = {
        __uint_as_float(u.x << 16),
        __uint_as_float(u.x & 0xffff0000u),
        __uint_as_float(u.y << 16),
        __uint_as_float(u.y & 0xffff0000u),
    };
    const int base_id = q * 4;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float v = vals[e];
      const int id = base_id + e;
      if (df_better(v, id, mv, mi)) {
        tv[ms] = v;
        ti[ms] = id;
        mv = tv[0];
        mi = ti[0];
        ms = 0;
#pragma unroll
        for (int j = 1; j < 16; ++j) {
          if (df_better(mv, mi, tv[j], ti[j])) {
            mv = tv[j];
            mi = ti[j];
            ms = j;
          }
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    sv16[tid * 16 + j] = (unsigned short)(__float_as_uint(tv[j]) >> 16);
    si16[tid * 16 + j] = ti[j];
  }
  __syncthreads();
  const int lane = tid & 31, w = tid >> 5;
  const long out_base = ((long)row * 8 + chunk) * 16;
  for (int round = 0; round < 16; ++round) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bs = -1;
    for (int j = 0; j < 16; ++j) {
      const int idx = tid * 16 + j;
      const float sv_f = __uint_as_float((unsigned)sv16[idx] << 16);
      if (si16[idx] != 0x7fffffff && df_better(sv_f, si16[idx], bv, bi)) {
        bv = sv_f;
        bi = si16[idx];
        bs = idx;
      }
    }
    float cv = bv;
    int ci = bi;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(cv, o, 32);
      const int oi = __shfl_xor(ci, o, 32);
      if (df_better(ov, oi, cv, ci)) {
        cv = ov;
        ci = oi;
      }
    }
    if (lane == 0) {
      rv[w] = cv;
      ri[w] = ci;
    }
    __syncthreads();
    float gv = rv[0];
    int gi = ri[0];
    for (int k = 1; k < 8; ++k) {
      if (df_better(rv[k], ri[k], gv, gi)) {
        gv = rv[k];
        gi = ri[k];
      }
    }
    if (bs >= 0 && bi == gi) si16[bs] = 0x7fffffff;
    if (tid == 0) {
      cand_s1[out_base + round] = (long long)(gi + id_offset);
      unary_s1[out_base + round] = gv;
    }
    __syncthreads();
  }
}

// Stage 2: merges `[rows, 128]` candidates into exact `[rows, 16]`.
// QW4-W8d: 1 barrier total (vs 32 barriers shipped); wave 0 holds all 128 items (4/lane) in regs!
// grid (rows, 1, 1), 128 lanes.
extern "C" __global__ __launch_bounds__(128) void qw4_df2_top16_bf16_s2(
    const long long* __restrict__ cand_s1, const float* __restrict__ unary_s1,
    long long* __restrict__ cand_out, float* __restrict__ unary_out) {
  __shared__ float sv[128];
  __shared__ int si[128];
  const int tid = threadIdx.x;
  const int row = blockIdx.x;
  const long in_base = (long)row * 128;
  sv[tid] = unary_s1[in_base + tid];
  si[tid] = (int)cand_s1[in_base + tid];
  __syncthreads();
  if (tid >= 32) return;
  float v[4];
  int id[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    v[e] = sv[e * 32 + tid];
    id[e] = si[e * 32 + tid];
  }
  const long out_base = (long)row * 16;
  for (int round = 0; round < 16; ++round) {
    float bv = v[0];
    int bi = id[0];
#pragma unroll
    for (int e = 1; e < 4; ++e) {
      if (df_better(v[e], id[e], bv, bi)) {
        bv = v[e];
        bi = id[e];
      }
    }
    float cv = bv;
    int ci = bi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(cv, o, 32);
      const int oi = __shfl_xor(ci, o, 32);
      if (df_better(ov, oi, cv, ci)) {
        cv = ov;
        ci = oi;
      }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (id[e] == ci) {
        v[e] = -INFINITY;
        id[e] = 0x7fffffff;
      }
    }
    if (tid == 0) {
      cand_out[out_base + round] = (long long)ci;
      unary_out[out_base + round] = cv;
    }
  }
}

// =========================================================================
// Phase 5: Native FITQ packed {t4, t6} D-Flash 2 drafter kernels
// (FITQ format by Morrowmake, Apache-2.0; Saber clean-room HIP kernels)
//   - Register-only orthonormal Sylvester H_128 + per-row (sx, sa) quantizers:
//       qw4_df2_conv_rot128_q8_n   (fused 2-tap conv + 1/2/3 independent sign_in banks)
//       qw4_df2_rot128_q8          (generic f32 row -> rotated int8 for o_proj / fc)
//       qw4_df2_silu_rot128_q8     (fused SwiGLU + rot128 + q8 for down_proj)
//       qw4_df2_cat5_rot128_q8     (fused 5-tap concat + rot128 + q8 for fc)
//   - Dense split-trellis {t4, t6} WMMA GEMMs (pure integer K-loop, 0 scale loads in K-loop):
//       qw4_df2_tq_mt1 / qw4_df2_tq_mt2 / qw4_df2_tq_mt4
// =========================================================================

#define DF_INV128 0.08838834764831845f

__device__ __forceinline__ float df_bfly(const float v, const int lane, const int m) {
  const float p = df_xor32_f(v, m);
  return (lane & m) ? (p - v) : (v + p);
}

__device__ __forceinline__ void df_had128(float (&v)[4], const int lane) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1];
  const float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float x = v[j];
    x = df_bfly(x, lane, 1);
    x = df_bfly(x, lane, 2);
    x = df_bfly(x, lane, 4);
    x = df_bfly(x, lane, 8);
    x = df_bfly(x, lane, 16);
    v[j] = x * DF_INV128;
  }
}

__device__ __forceinline__ int df_i8_q(float x, float inv) {
  float q = rintf(x * inv);
  q = fminf(fmaxf(q, -127.0f), 127.0f);
  return (int)q;
}

__device__ __forceinline__ unsigned df_pack4_i8(const float (&v)[4], float inv, int& sum_acc) {
  const int q0 = df_i8_q(v[0], inv);
  const int q1 = df_i8_q(v[1], inv);
  const int q2 = df_i8_q(v[2], inv);
  const int q3 = df_i8_q(v[3], inv);
  sum_acc += q0 + q1 + q2 + q3;
  return ((unsigned)(unsigned char)(signed char)q0) |
         (((unsigned)(unsigned char)(signed char)q1) << 8) |
         (((unsigned)(unsigned char)(signed char)q2) << 16) |
         (((unsigned)(unsigned char)(signed char)q3) << 24);
}

__device__ __forceinline__ int df_bsum256_i(int v, int* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += df_xor32_i(v, o);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  int s = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += red[i];
  return s;
}

// Fused 2-tap conv(side=0, acc=0) + 1/2/3 independent sign_in + H_128 + per-row int8 quant on K=2048.
// grid (M, 1, 1), 256 threads (8 waves x 2 blocks of 128 = 2048).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_conv_rot128_q8_n(
    const float* __restrict__ x, int ldx, const float* __restrict__ cf,
    const unsigned short* __restrict__ base, const unsigned* __restrict__ sig0,
    const unsigned* __restrict__ sig1, const unsigned* __restrict__ sig2, int nbanks,
    signed char* __restrict__ qa, float* __restrict__ sx, int* __restrict__ sa,
    long x_bank_stride, int s_bank_stride) {
  __shared__ float red_f[8];
  __shared__ int red_i[8];
  const int r = blockIdx.x, t = r & 7;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* c = cf + (long)r * DF_CP;
  float raw[2][4];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int b = wave + p * 8;
    const int h0 = b * 128 + lane * 4;
    const int g = h0 >> 4;
    const float c0 = c[g];
    const float4 xv0 = *(const float4*)(x + (long)r * ldx + h0);
    const uint2 bv0 = *(const uint2*)(base + h0);
    const float b0[4] = {df_bf2f(bv0.x & 0xffffu), df_bf2f(bv0.x >> 16),
                         df_bf2f(bv0.y & 0xffffu), df_bf2f(bv0.y >> 16)};
    raw[p][0] = (b0[0] + c0) * xv0.x;
    raw[p][1] = (b0[1] + c0) * xv0.y;
    raw[p][2] = (b0[2] + c0) * xv0.z;
    raw[p][3] = (b0[3] + c0) * xv0.w;
    if (t >= 1) {
      const float c1 = c[DF_G + g];
      const float4 xv1 = *(const float4*)(x + (long)(r - 1) * ldx + h0);
      const uint2 bv1 = *(const uint2*)(base + DF_D + h0);
      const float b1[4] = {df_bf2f(bv1.x & 0xffffu), df_bf2f(bv1.x >> 16),
                           df_bf2f(bv1.y & 0xffffu), df_bf2f(bv1.y >> 16)};
      raw[p][0] = raw[p][0] + (b1[0] + c1) * xv1.x;
      raw[p][1] = raw[p][1] + (b1[1] + c1) * xv1.y;
      raw[p][2] = raw[p][2] + (b1[2] + c1) * xv1.z;
      raw[p][3] = raw[p][3] + (b1[3] + c1) * xv1.w;
    }
  }
  const unsigned* sigs[3] = {sig0, sig1, sig2};
  for (int bi = 0; bi < nbanks; ++bi) {
    const unsigned* sig = sigs[bi];
    float rot[2][4];
    float amax = 0.f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int b = wave + p * 8;
      const int h0 = b * 128 + lane * 4;
      const unsigned sb = sig ? (sig[h0 >> 5] >> (h0 & 31)) : 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) rot[p][j] = ((sb >> j) & 1u) ? -raw[p][j] : raw[p][j];
      df_had128(rot[p], lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(rot[p][j]));
    }
    amax = df_bmax256(amax, red_f);
    float sc = __fdiv_rn(amax, 127.0f);
    if (!(sc > 0.f)) sc = 1.f;
    const float inv = __fdiv_rn(1.0f, sc);
    int sum_q = 0;
    signed char* dst = qa + (long)bi * x_bank_stride + (long)r * DF_D;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int b = wave + p * 8;
      const int h0 = b * 128 + lane * 4;
      *(unsigned*)(dst + h0) = df_pack4_i8(rot[p], inv, sum_q);
    }
    const int tot_q = df_bsum256_i(sum_q, red_i);
    if (threadIdx.x == 0) {
      sx[bi * s_bank_stride + r] = sc;
      sa[bi * s_bank_stride + r] = tot_q;
    }
  }
}

// Generic f32 row -> sign_in + H_128 + per-row int8 quant (supports K=1024/2048/3072/10240).
// grid (M, 1, 1), 256 threads.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_rot128_q8(
    const float* __restrict__ x, int ldx, int K, const unsigned* __restrict__ sig,
    signed char* __restrict__ qa, float* __restrict__ sx, int* __restrict__ sa) {
  __shared__ float red_f[8];
  __shared__ int red_i[8];
  const int r = blockIdx.x;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nb = K >> 7;
  const float* xr = x + (long)r * ldx;
  signed char* dst = qa + (long)r * K;
  if (nb <= 24) {
    float rot[3][4];
    float amax = 0.f;
    const int np = (nb + 7) >> 3;
    for (int p = 0; p < np; ++p) {
      const int b = wave + p * 8;
      if (b < nb) {
        const int h0 = b * 128 + lane * 4;
        const float4 xv = *(const float4*)(xr + h0);
        const unsigned sb = sig ? (sig[h0 >> 5] >> (h0 & 31)) : 0u;
        rot[p][0] = (sb & 1u) ? -xv.x : xv.x;
        rot[p][1] = (sb & 2u) ? -xv.y : xv.y;
        rot[p][2] = (sb & 4u) ? -xv.z : xv.z;
        rot[p][3] = (sb & 8u) ? -xv.w : xv.w;
        df_had128(rot[p], lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(rot[p][j]));
      }
    }
    amax = df_bmax256(amax, red_f);
    float sc = __fdiv_rn(amax, 127.0f);
    if (!(sc > 0.f)) sc = 1.f;
    const float inv = __fdiv_rn(1.0f, sc);
    int sum_q = 0;
    for (int p = 0; p < np; ++p) {
      const int b = wave + p * 8;
      if (b < nb) {
        const int h0 = b * 128 + lane * 4;
        *(unsigned*)(dst + h0) = df_pack4_i8(rot[p], inv, sum_q);
      }
    }
    const int tot_q = df_bsum256_i(sum_q, red_i);
    if (threadIdx.x == 0) {
      sx[r] = sc;
      sa[r] = tot_q;
    }
  } else {
    float amax = 0.f;
    for (int b = wave; b < nb; b += 8) {
      const int h0 = b * 128 + lane * 4;
      const float4 xv = *(const float4*)(xr + h0);
      const unsigned sb = sig ? (sig[h0 >> 5] >> (h0 & 31)) : 0u;
      float rot[4] = {(sb & 1u) ? -xv.x : xv.x, (sb & 2u) ? -xv.y : xv.y,
                      (sb & 4u) ? -xv.z : xv.z, (sb & 8u) ? -xv.w : xv.w};
      df_had128(rot, lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(rot[j]));
    }
    amax = df_bmax256(amax, red_f);
    float sc = __fdiv_rn(amax, 127.0f);
    if (!(sc > 0.f)) sc = 1.f;
    const float inv = __fdiv_rn(1.0f, sc);
    int sum_q = 0;
    for (int b = wave; b < nb; b += 8) {
      const int h0 = b * 128 + lane * 4;
      const float4 xv = *(const float4*)(xr + h0);
      const unsigned sb = sig ? (sig[h0 >> 5] >> (h0 & 31)) : 0u;
      float rot[4] = {(sb & 1u) ? -xv.x : xv.x, (sb & 2u) ? -xv.y : xv.y,
                      (sb & 4u) ? -xv.z : xv.z, (sb & 8u) ? -xv.w : xv.w};
      df_had128(rot, lane);
      *(unsigned*)(dst + h0) = df_pack4_i8(rot, inv, sum_q);
    }
    const int tot_q = df_bsum256_i(sum_q, red_i);
    if (threadIdx.x == 0) {
      sx[r] = sc;
      sa[r] = tot_q;
    }
  }
}

// Fused silu(gate)*up + sign_in + H_128 + per-row int8 quant on merged `gu [M, 2 * ff_loc]` (`ff_loc=3072`).
// grid (M, 1, 1), 256 threads (8 waves x 3 blocks of 128 = 3072).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_silu_rot128_q8(
    const float* __restrict__ gu, int ff_loc, const unsigned* __restrict__ sig,
    signed char* __restrict__ qa, float* __restrict__ sx, int* __restrict__ sa) {
  __shared__ float red_f[8];
  __shared__ int red_i[8];
  const int r = blockIdx.x;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* row = gu + (long)r * (2 * ff_loc);
  const int nb = ff_loc >> 7;
  const int np = (nb + 7) >> 3;
  float rot[3][4];
  float amax = 0.f;
  for (int p = 0; p < np; ++p) {
    const int b = wave + p * 8;
    if (b < nb) {
      const int h0 = b * 128 + lane * 4;
      const float4 gv = *(const float4*)(row + h0);
      const float4 uv = *(const float4*)(row + ff_loc + h0);
      const unsigned sb = sig ? (sig[h0 >> 5] >> (h0 & 31)) : 0u;
      const float v0 = (gv.x * __builtin_amdgcn_rcpf(1.0f + __expf(-gv.x))) * uv.x;
      const float v1 = (gv.y * __builtin_amdgcn_rcpf(1.0f + __expf(-gv.y))) * uv.y;
      const float v2 = (gv.z * __builtin_amdgcn_rcpf(1.0f + __expf(-gv.z))) * uv.z;
      const float v3 = (gv.w * __builtin_amdgcn_rcpf(1.0f + __expf(-gv.w))) * uv.w;
      rot[p][0] = (sb & 1u) ? -v0 : v0;
      rot[p][1] = (sb & 2u) ? -v1 : v1;
      rot[p][2] = (sb & 4u) ? -v2 : v2;
      rot[p][3] = (sb & 8u) ? -v3 : v3;
      df_had128(rot[p], lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(rot[p][j]));
    }
  }
  amax = df_bmax256(amax, red_f);
  float sc = __fdiv_rn(amax, 127.0f);
  if (!(sc > 0.f)) sc = 1.f;
  const float inv = __fdiv_rn(1.0f, sc);
  int sum_q = 0;
  signed char* dst = qa + (long)r * ff_loc;
  for (int p = 0; p < np; ++p) {
    const int b = wave + p * 8;
    if (b < nb) {
      const int h0 = b * 128 + lane * 4;
      *(unsigned*)(dst + h0) = df_pack4_i8(rot[p], inv, sum_q);
    }
  }
  const int tot_q = df_bsum256_i(sum_q, red_i);
  if (threadIdx.x == 0) {
    sx[r] = sc;
    sa[r] = tot_q;
  }
}

// TP=1 variant of qw4_df2_silu_rot128_q8 for ff_loc = 6144 (48 blocks of 128 -> 6 blocks/wave, 0 spills).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_silu_rot128_q8_tp1(
    const float* __restrict__ gu, int ff_loc, const unsigned* __restrict__ sig,
    signed char* __restrict__ qa, float* __restrict__ sx, int* __restrict__ sa) {
  __shared__ float red_f[8];
  __shared__ int red_i[8];
  const int r = blockIdx.x;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* row = gu + (long)r * (2 * ff_loc);
  const int nb = ff_loc >> 7;
  float rot[6][4];
  float amax = 0.f;
#pragma unroll
  for (int p = 0; p < 6; ++p) {
    const int b = wave + p * 8;
    if (b < nb) {
      const int h0 = b * 128 + lane * 4;
      const float4 gv = *(const float4*)(row + h0);
      const float4 uv = *(const float4*)(row + ff_loc + h0);
      const unsigned sb = sig ? (sig[h0 >> 5] >> (h0 & 31)) : 0u;
      const float v0 = (gv.x * __builtin_amdgcn_rcpf(1.0f + __expf(-gv.x))) * uv.x;
      const float v1 = (gv.y * __builtin_amdgcn_rcpf(1.0f + __expf(-gv.y))) * uv.y;
      const float v2 = (gv.z * __builtin_amdgcn_rcpf(1.0f + __expf(-gv.z))) * uv.z;
      const float v3 = (gv.w * __builtin_amdgcn_rcpf(1.0f + __expf(-gv.w))) * uv.w;
      rot[p][0] = (sb & 1u) ? -v0 : v0;
      rot[p][1] = (sb & 2u) ? -v1 : v1;
      rot[p][2] = (sb & 4u) ? -v2 : v2;
      rot[p][3] = (sb & 8u) ? -v3 : v3;
      df_had128(rot[p], lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(rot[p][j]));
    }
  }
  amax = df_bmax256(amax, red_f);
  float sc = __fdiv_rn(amax, 127.0f);
  if (!(sc > 0.f)) sc = 1.f;
  const float inv = __fdiv_rn(1.0f, sc);
  int sum_q = 0;
  signed char* dst = qa + (long)r * ff_loc;
#pragma unroll
  for (int p = 0; p < 6; ++p) {
    const int b = wave + p * 8;
    if (b < nb) {
      const int h0 = b * 128 + lane * 4;
      *(unsigned*)(dst + h0) = df_pack4_i8(rot[p], inv, sum_q);
    }
  }
  const int tot_q = df_bsum256_i(sum_q, red_i);
  if (threadIdx.x == 0) {
    sx[r] = sc;
    sa[r] = tot_q;
  }
}
// grid (M, 1, 1), 256 threads.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_cat5_rot128_q8(
    const unsigned short* __restrict__ taps_bf16, const float* __restrict__ taps_f32,
    long plane, int row0, const unsigned* __restrict__ sig,
    signed char* __restrict__ qa, float* __restrict__ sx, int* __restrict__ sa) {
  __shared__ float red_f[8];
  __shared__ int red_i[8];
  const int r = blockIdx.x;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  constexpr int NB = 80; // 5 * 2048 / 128
  constexpr int ITERS = NB / 8; // 10 blocks per wave -> 40 VGPRs cached (1 DRAM pass + 1 FWHT!)
  float rv[ITERS][4];
  float amax = 0.f;
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int b = wave + it * 8;
    const int tap = b >> 4;
    const int d0 = (b & 15) * 128 + lane * 4;
    const int h0 = b * 128 + lane * 4;
    const long off = (long)tap * plane + (long)(row0 + r) * DF_D + d0;
    float v[4];
    if (taps_bf16) {
      const uint2 u = *(const uint2*)(taps_bf16 + off);
      v[0] = df_bf2f(u.x & 0xffffu);
      v[1] = df_bf2f(u.x >> 16);
      v[2] = df_bf2f(u.y & 0xffffu);
      v[3] = df_bf2f(u.y >> 16);
    } else {
      const float4 f4 = *(const float4*)(taps_f32 + off);
      v[0] = f4.x; v[1] = f4.y; v[2] = f4.z; v[3] = f4.w;
    }
    const unsigned sb = sig ? (sig[h0 >> 5] >> (h0 & 31)) : 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = ((sb >> j) & 1u) ? -v[j] : v[j];
    df_had128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      rv[it][j] = v[j];
      amax = fmaxf(amax, fabsf(v[j]));
    }
  }
  amax = df_bmax256(amax, red_f);
  float sc = __fdiv_rn(amax, 127.0f);
  if (!(sc > 0.f)) sc = 1.f;
  const float inv = __fdiv_rn(1.0f, sc);
  int sum_q = 0;
  signed char* dst = qa + (long)r * (5 * DF_D);
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int b = wave + it * 8;
    const int h0 = b * 128 + lane * 4;
    *(unsigned*)(dst + h0) = df_pack4_i8(rv[it], inv, sum_q);
  }
  const int tot_q = df_bsum256_i(sum_q, red_i);
  if (threadIdx.x == 0) {
    sx[r] = sc;
    sa[r] = tot_q;
  }
}

// ---- Split-trellis {t4, t6} WMMA GEMMs (pure integer K-loop, 0 scale loads in K-loop) ----
__device__ __forceinline__ unsigned df_q3k0(int ph) {
  return ph == 0 ? 0xA4B0A0D3u : ph == 1 ? 0x56A38BFBu : ph == 2 ? 0x67BC822Du : 0xED744423u;
}
__device__ __forceinline__ unsigned df_q3k1(int ph) {
  return ph == 0 ? 0xCA260199u : ph == 1 ? 0xE0A3BAE7u : ph == 2 ? 0x30541CA5u : 0x6764AA37u;
}

template <bool T6>
struct DfPlan46T {
  unsigned off[3], sh[2], ka[2], kb[2], kc[2];
  __device__ __forceinline__ DfPlan46T(int lane) {
    const int n = lane & 15, h = lane >> 4;
    off[0] = (unsigned)((n + 15) % 16) * 4u;
    off[1] = (unsigned)n * 4u;
    off[2] = T6 ? (unsigned)(16 + 2 * n + h) * 4u : (unsigned)(16 + n) * 4u;
    sh[0] = h ? 8u : 24u;
    sh[1] = h ? 0u : 16u;
    ka[0] = df_q3k0(2 * h); ka[1] = df_q3k0(2 * h + 1);
    kb[0] = df_q3k1(2 * h); kb[1] = df_q3k1(2 * h + 1);
    kc[0] = (unsigned)((4 * h - 2) & 31); kc[1] = (unsigned)((4 * h) & 31);
#pragma unroll
    for (int i = 0; i < 3; ++i) asm volatile("" : "+v"(off[i]));
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      asm volatile("" : "+v"(sh[j])); asm volatile("" : "+v"(ka[j]));
      asm volatile("" : "+v"(kb[j])); asm volatile("" : "+v"(kc[j]));
    }
  }
};

template <bool T6>
__device__ __forceinline__ void df_ldw46(__amdgpu_buffer_rsrc_t rs, int soff, const DfPlan46T<T6>& P, unsigned (&w)[3]) {
#pragma unroll
  for (int i = 0; i < 3; ++i) w[i] = __builtin_amdgcn_raw_buffer_load_b32(rs, (int)P.off[i], soff, 0);
}

template <bool T6>
__device__ __forceinline__ df2_i8v2 df_frag46(const unsigned (&w)[3], const DfPlan46T<T6>& P) {
  df2_i8v2 r;
  if constexpr (T6) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const unsigned x = __builtin_amdgcn_alignbit(w[0], w[1], P.sh[j]);
      const unsigned A = x * P.ka[j], B = x * P.kb[j];
      const unsigned c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const unsigned f = (w[2] >> (4u * j)) & 0x0F0F0F0Fu;
      r[j] = (int)((c << 2) + f * 3u);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const unsigned x = __builtin_amdgcn_alignbit(w[0], w[1], P.sh[j]);
      const unsigned A = x * P.ka[j], B = x * P.kb[j];
      const unsigned c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const unsigned f4 = __builtin_amdgcn_alignbit(w[2], w[2], P.kc[j]) & 0x0C0C0C0Cu;
      r[j] = (int)(c + f4);
    }
  }
  return r;
}

template <int MT, bool T6, int D>
__device__ __forceinline__ void qw4_df2_tq_body(
    const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa,
    long x_bank_stride, int s_bank_stride, int split1, int split2,
    const char* __restrict__ W, const float* __restrict__ s_eff,
    float* __restrict__ Y, int ldc, int M, int N, int K, int (&red)[7][256]) {
  constexpr int NW = 8;
  const int nt = blockIdx.x, mt = blockIdx.y;
  const int n0 = nt * 16, row0 = mt * (16 * MT);
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int h = lane >> 4;
  constexpr int tb = T6 ? 192 : 128;
  const int KT = K >> 4;
  const int bank = (n0 < split1) ? 0 : (n0 < split2 ? 1 : 2);
  const signed char* Xb = X + (long)bank * x_bank_stride;
  const float* sxb = sx + bank * s_bank_stride;
  const int* sab = sa + bank * s_bank_stride;
  const DfPlan46T<T6> P(lane);
  int xoff[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int tok = row0 + 16 * m + (lane & 15);
    xoff[m] = (tok < M ? tok : 0) * K + 8 * h;
  }
  const __amdgpu_buffer_rsrc_t xs =
      __builtin_amdgcn_make_buffer_rsrc((void*)Xb, (short)0, 0x7FFFFFF0, 0x31004000);
  const __amdgpu_buffer_rsrc_t ws = __builtin_amdgcn_make_buffer_rsrc(
      (void*)(W + (size_t)nt * KT * tb), (short)0, 0x7FFFFFF0, 0x31004000);
  df2_i8v8 acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = (df2_i8v8){0, 0, 0, 0, 0, 0, 0, 0};
  unsigned cw[D][3], nw[D][3];
  int kt0 = wave * D;
#pragma unroll
  for (int d = 0; d < D; ++d) {
    if (kt0 + d < KT) df_ldw46<T6>(ws, (kt0 + d) * tb, P, cw[d]);
  }
  constexpr int STEP = NW * D;
#pragma unroll 2
  for (; kt0 < KT; kt0 += STEP) {
    // Load current-step X activations BEFORE issuing next-step weight prefetches so gfx12 FIFO
    // s_wait_loadcnt retires X before nw!
    df2_i8v2 bv[D][MT];
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int kt = kt0 + d;
      if (kt < KT) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          bv[d][m] = __builtin_bit_cast(
              df2_i8v2, __builtin_amdgcn_raw_buffer_load_b64(xs, xoff[m], 16 * kt, 0));
        }
      }
    }
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (kt0 + STEP + d < KT) df_ldw46<T6>(ws, (kt0 + STEP + d) * tb, P, nw[d]);
    }
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int kt = kt0 + d;
      if (kt < KT) {
        const df2_i8v2 a = df_frag46<T6>(cw[d], P);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          acc[m] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, true, bv[d][m], acc[m], false);
        }
      }
    }
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int i = 0; i < 3; ++i) cw[d][i] = nw[d][i];
  }
  // Reduce one M-tile at a time through the shared 7,168 B `red[7][256]` (8x smaller LDS on mt4!).
  constexpr long long c256 = T6 ? 28800ll : 7296ll;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    if (m > 0) __syncthreads();
    if (wave > 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) red[wave - 1][i * 32 + lane] = acc[m][i];
    }
    __syncthreads();
    if (wave == 0) {
#pragma unroll
      for (int w = 0; w < NW - 1; ++w)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] += red[w][i * 32 + lane];
      const int tok = row0 + 16 * m + (lane & 15);
      if (tok < M) {
        const float s = sxb[tok];
        const long long z = c256 * (long long)sab[tok];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int n = n0 + 8 * h + i;
          if (n < N) {
            float v = (float)(256ll * (long long)acc[m][i] - z);
            v = v * s;
            v = v * s_eff[n];
            Y[(long)tok * ldc + n] = v;
          }
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void qw4_df2_tq_mt1(
    const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa,
    long x_bank_stride, int s_bank_stride, int split1, int split2,
    const char* __restrict__ W, const float* __restrict__ s_eff, int is_t6,
    float* __restrict__ Y, int ldc, int M, int N, int K) {
  __shared__ int red[7][256];
  if (is_t6) qw4_df2_tq_body<1, true, 2>(X, sx, sa, x_bank_stride, s_bank_stride, split1, split2, W, s_eff, Y, ldc, M, N, K, red);
  else qw4_df2_tq_body<1, false, 2>(X, sx, sa, x_bank_stride, s_bank_stride, split1, split2, W, s_eff, Y, ldc, M, N, K, red);
}

extern "C" __global__ __launch_bounds__(256) void qw4_df2_tq_mt2(
    const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa,
    long x_bank_stride, int s_bank_stride, int split1, int split2,
    const char* __restrict__ W, const float* __restrict__ s_eff, int is_t6,
    float* __restrict__ Y, int ldc, int M, int N, int K) {
  __shared__ int red[7][256];
  if (is_t6) qw4_df2_tq_body<2, true, 1>(X, sx, sa, x_bank_stride, s_bank_stride, split1, split2, W, s_eff, Y, ldc, M, N, K, red);
  else qw4_df2_tq_body<2, false, 1>(X, sx, sa, x_bank_stride, s_bank_stride, split1, split2, W, s_eff, Y, ldc, M, N, K, red);
}

extern "C" __global__ __launch_bounds__(256) void qw4_df2_tq_mt4(
    const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa,
    long x_bank_stride, int s_bank_stride, int split1, int split2,
    const char* __restrict__ W, const float* __restrict__ s_eff, int is_t6,
    float* __restrict__ Y, int ldc, int M, int N, int K) {
  __shared__ int red[7][256];
  if (is_t6) qw4_df2_tq_body<4, true, 1>(X, sx, sa, x_bank_stride, s_bank_stride, split1, split2, W, s_eff, Y, ldc, M, N, K, red);
  else qw4_df2_tq_body<4, false, 1>(X, sx, sa, x_bank_stride, s_bank_stride, split1, split2, W, s_eff, Y, ldc, M, N, K, red);
}

// =========================================================================
// Wave 1: Drafter Hot-Vocab Top-16 Stage 1 + P2P ptoks Push/Recv
// =========================================================================

__device__ __forceinline__ unsigned short df_bf16_to_ord(unsigned short u) {
  if (u == 0x8000u) u = 0x0000u;
  return (u & 0x8000u) ? (unsigned short)(~u) : (unsigned short)(u ^ 0x8000u);
}

// QW4-W8d: Zero-scratch 1.5 KiB-LDS L2-hot 2-level radix-histogram top-16 (3.5x-6.8x faster than
// 32 KiB-LDS per-thread top-16 insertion sort; 100% bit-exact including ties and zeros).
// grid (rows, 8), 256 lanes.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_top16_bf16_s1_hot(
    const unsigned short* __restrict__ lg, int ld, int n, const unsigned* __restrict__ hot_ids,
    long long* __restrict__ cand_s1, float* __restrict__ unary_s1) {
  __shared__ unsigned hist[256];
  __shared__ unsigned s_hi_bin;
  __shared__ unsigned s_lo_bin;
  __shared__ unsigned s_n_gt;
  __shared__ float s_val[32];
  __shared__ int s_id[32];
  __shared__ int s_eq_min[8];

  const int tid = threadIdx.x;
  const int row = blockIdx.x, chunk = blockIdx.y;
  const int n4 = n >> 2;
  const int c4 = (n4 + 7) >> 3;
  const int q0 = chunk * c4;
  const int q1 = min(q0 + c4, n4);
  const uint2* x4 = (const uint2*)(lg + (long)row * ld);

  hist[tid] = 0u;
  __syncthreads();
  for (int q = q0 + tid; q < q1; q += 256) {
    const uint2 u = x4[q];
    atomicAdd(&hist[df_bf16_to_ord((unsigned short)(u.x & 0xffffu)) >> 8], 1u);
    atomicAdd(&hist[df_bf16_to_ord((unsigned short)(u.x >> 16)) >> 8], 1u);
    atomicAdd(&hist[df_bf16_to_ord((unsigned short)(u.y & 0xffffu)) >> 8], 1u);
    atomicAdd(&hist[df_bf16_to_ord((unsigned short)(u.y >> 16)) >> 8], 1u);
  }
  __syncthreads();

  if (tid < 32) {
    const int b_hi = 255 - tid * 8;
    unsigned sum = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += hist[b_hi - j];
    unsigned inc = sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      unsigned up = __shfl_up(inc, d, 32);
      if (tid >= d) inc += up;
    }
    const unsigned excl = inc - sum;
    if (excl < 16u && inc >= 16u) {
      unsigned acc = excl;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc += hist[b_hi - j];
        if (acc >= 16u) { s_hi_bin = (unsigned)(b_hi - j); break; }
      }
    }
  }
  __syncthreads();

  const unsigned hi_bin = s_hi_bin;
  const unsigned hi_thr = hi_bin << 8;

  hist[tid] = 0u;
  if (tid == 0) s_n_gt = 0u;
  __syncthreads();
  unsigned local_gt = 0u;
  for (int q = q0 + tid; q < q1; q += 256) {
    const uint2 u = x4[q];
    const unsigned o[4] = {
        df_bf16_to_ord((unsigned short)(u.x & 0xffffu)),
        df_bf16_to_ord((unsigned short)(u.x >> 16)),
        df_bf16_to_ord((unsigned short)(u.y & 0xffffu)),
        df_bf16_to_ord((unsigned short)(u.y >> 16)),
    };
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if ((o[e] >> 8) == hi_bin) atomicAdd(&hist[o[e] & 0xffu], 1u);
      else if (o[e] > hi_thr) local_gt++;
    }
  }
  if (local_gt) atomicAdd(&s_n_gt, local_gt);
  __syncthreads();

  const unsigned need = 16u - s_n_gt;
  if (tid < 32) {
    const int b_hi = 255 - tid * 8;
    unsigned sum = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += hist[b_hi - j];
    unsigned inc = sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      unsigned up = __shfl_up(inc, d, 32);
      if (tid >= d) inc += up;
    }
    const unsigned excl = inc - sum;
    if (excl < need && inc >= need) {
      unsigned acc = excl;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc += hist[b_hi - j];
        if (acc >= need) { s_lo_bin = (unsigned)(b_hi - j); break; }
      }
    }
  }
  __syncthreads();

  const unsigned exact_thr = (hi_bin << 8) | s_lo_bin;
  if (tid == 0) s_n_gt = 0u;
  __syncthreads();

  int my_eq_id = 0x7fffffff;
  for (int q = q0 + tid; q < q1; q += 256) {
    const uint2 u = x4[q];
    const unsigned short raw[4] = {
        (unsigned short)(u.x & 0xffffu), (unsigned short)(u.x >> 16),
        (unsigned short)(u.y & 0xffffu), (unsigned short)(u.y >> 16),
    };
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const unsigned o = df_bf16_to_ord(raw[e]);
      if (o > exact_thr) {
        const unsigned slot = atomicAdd(&s_n_gt, 1u);
        s_val[slot] = df_bf2f(raw[e]);
        s_id[slot] = (int)hot_ids[q * 4 + e];
      } else if (o == exact_thr) {
        const int gid = (int)hot_ids[q * 4 + e];
        if (gid < my_eq_id) my_eq_id = gid;
      }
    }
  }
  __syncthreads();

  const int n_strict = (int)s_n_gt;
  const int rem = 16 - n_strict;
  const float eq_val = df_bf2f((unsigned short)((exact_thr & 0x8000u) ? (exact_thr ^ 0x8000u) : (~exact_thr)));
  const int lane = tid & 31, w = tid >> 5;
  int last_picked = -1;
  for (int r = 0; r < rem; ++r) {
    if (r > 0 && my_eq_id == last_picked) {
      int next_min = 0x7fffffff;
      for (int q = q0 + tid; q < q1; q += 256) {
        const uint2 u = x4[q];
        const unsigned short raw[4] = {
            (unsigned short)(u.x & 0xffffu), (unsigned short)(u.x >> 16),
            (unsigned short)(u.y & 0xffffu), (unsigned short)(u.y >> 16),
        };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (df_bf16_to_ord(raw[e]) == exact_thr) {
            const int gid = (int)hot_ids[q * 4 + e];
            if (gid > last_picked && gid < next_min) next_min = gid;
          }
        }
      }
      my_eq_id = next_min;
    }
    int best = my_eq_id;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) best = min(best, __shfl_xor(best, d, 32));
    if (lane == 0) s_eq_min[w] = best;
    __syncthreads();
    int gbest = s_eq_min[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) gbest = min(gbest, s_eq_min[j]);
    if (tid == 0) {
      s_val[n_strict + r] = eq_val;
      s_id[n_strict + r] = gbest;
    }
    last_picked = gbest;
    __syncthreads();
  }

  if (tid < 16) {
    const float myv = s_val[tid];
    const int myi = s_id[tid];
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (df_better(s_val[j], s_id[j], myv, myi)) rank++;
    }
    const long out_base = ((long)row * 8 + chunk) * 16;
    cand_s1[out_base + rank] = (long long)myi;
    unary_s1[out_base + rank] = myv;
  }
}

// Rank 0 coupled greedy walk + FineGrained P2P push of `ptoks` to Rank 1 (eliminates host socket
// RTT `qw4dfp.b1.drafts` on every decode step). grid (1, 1, 1), 256 lanes (8 waves = up to 8 seqs).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_walk_couple_p2p(
    const float* __restrict__ scores, const long long* __restrict__ cand, int nseq, int k, float cap,
    const unsigned* __restrict__ couple, int* __restrict__ ptoks, int pstride,
    int* __restrict__ peer_ptoks, unsigned* __restrict__ peer_flags, unsigned* __restrict__ ctr) {
  __shared__ unsigned s_seq;
  const unsigned seq = sar::take_seq(ctr, 65, &s_seq);
  const int slot_off = (int)(seq & 1u) * (8 * pstride);
  const int s = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (s < nseq) {
    const unsigned lo = couple[s * 5 + 0];
    const unsigned hi = couple[s * 5 + 1];
    const unsigned p1 = couple[s * 5 + 2];
    const unsigned invt_bits = couple[s * 5 + 3];
    const unsigned tk = couple[s * 5 + 4];
    const unsigned long long base = ((unsigned long long)hi << 32) | (unsigned long long)lo;
    const float invt = __uint_as_float(invt_bits);
    if (lane == 0) {
      peer_ptoks[slot_off + s * pstride] = ptoks[s * pstride];
    }
    int pred = 0;
    for (int j = 0; j < k; ++j) {
      const long row = (long)s * k + j;
      const float raw = lane < 16 ? scores[(row * 16 + pred) * 16 + lane] : -INFINITY;
      const float sv = lane < 16 ? cap * tanhf(raw / cap) : -INFINITY;
      const int id = lane < 16 ? (int)cand[row * 16 + lane] : 0x7fffffff;
      float mx = sv;
      for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
      float ex = lane < 16 ? expf(sv - mx) : 0.f;
      float sum = ex;
      for (int o = 16; o > 0; o >>= 1) sum = sum + __shfl_xor(sum, o, 32);
      float key_v = sv;
      if (invt_bits != 0u && lane < 16) {
        bool allow = true;
        if (tk != 0u && tk < 16u) {
          int rnk = 0;
          for (int c = 0; c < 16; ++c) {
            const float ov = __shfl(sv, c, 32);
            const int oi = __shfl(id, c, 32);
            if (df_better(ov, oi, sv, id)) ++rnk;
          }
          allow = (unsigned)rnk < tk;
        }
        if (allow) {
          const unsigned long long key =
              base ^ df_fnc_mix((unsigned long long)(p1 + (unsigned)j) * 0x00FF51AFD7ED558Dull);
          const float e = df_fnc_noise(key, (unsigned)id);
          key_v = sv * invt - __logf(e);
        } else {
          key_v = -INFINITY;
        }
      }
      float bv = key_v;
      int bi = id, bc = lane;
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        const int oc = __shfl_xor(bc, o, 32);
        if (df_better(ov, oi, bv, bi)) {
          bv = ov;
          bi = oi;
          bc = oc;
        }
      }
      const float p_win = __shfl(ex, bc, 32) / sum;
      if (lane == 0) {
        ptoks[s * pstride + 1 + j] = bi;
        ptoks[s * pstride + 9 + j] = __float_as_int(p_win);
        peer_ptoks[slot_off + s * pstride + 1 + j] = bi;
        peer_ptoks[slot_off + s * pstride + 9 + j] = __float_as_int(p_win);
      }
      pred = bc;
    }
  }
  sar::drain_and_sync(3);
  if (threadIdx.x == 0) sar::flag_release(&peer_flags[65], seq);
}

// Rank 1 receives `ptoks` pushed by Rank 0's `qw4_df2_walk_couple_p2p` into local `btab + T_PTOKS`.
// grid (1, 1, 1), 128 lanes (covers up to 8 seqs x 16 ints = 128 ints).
extern "C" __global__ __launch_bounds__(128) void qw4_df2_ptoks_p2p_recv(
    const int* __restrict__ my_ptoks, unsigned* __restrict__ my_flags, unsigned* __restrict__ ctr,
    int* __restrict__ dst_ptoks, int nseq, int pstride) {
  __shared__ unsigned s_seq;
  const int tid = threadIdx.x;
  const unsigned seq = sar::take_seq(ctr, 65, &s_seq);
  if (tid == 0) {
    unsigned long long z = 0;
    while (sar::flag_acquire(&my_flags[65]) < seq) {
      if (++z > SABER_AR_SPIN_MAX) __builtin_trap();
    }
  }
  __syncthreads();
  const int slot_off = (int)(seq & 1u) * (8 * pstride);
  const int tot = nseq * pstride;
  if (tid < tot) {
    dst_ptoks[tid] = my_ptoks[slot_off + tid];
  }
}

// =========================================================================
// QW4-W8c: WMMA BF16 GQA-8 + 8-row-shared DFlash2 Context Attention
//   64x KV reuse across all 8 rows x 8 Q heads of a sequence (1.3x-10.0x faster).
// =========================================================================
static __device__ __forceinline__ void df_lds_bar() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

extern "C" __global__ __launch_bounds__(128) void qw4_df2_attn_wmma_split(
    const float* __restrict__ q, int ldq, const unsigned short* __restrict__ kr,
    const unsigned short* __restrict__ vr, long sstride, const float* __restrict__ bk,
    const float* __restrict__ bv, int ldb, const int* __restrict__ ppos,
    const int* __restrict__ slots, float* __restrict__ part_o, float* __restrict__ part_ml,
    int splits, float scale) {
  // Double-buffered sK + sVt (20,992 B LDS -> still 3 WGs/CU): overlaps next-tile KV loads with
  // current-tile Q*K^T + softmax + P*V WMMA and halves LDS barriers from 2 -> 1 per tile.
  __shared__ unsigned short sK[2][16][136];
  __shared__ unsigned short sVt[2][128][24];

  const int sq = blockIdx.x, sp = blockIdx.y;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int q_local = lane & 15;
  const int kh = (lane >> 4) * 8;
  const int q_idx = wave * 16 + q_local;
  const int t = q_idx >> 3;
  const int h = q_idx & 7;
  const int row = sq * 8 + t;

  const int p = ppos[sq];
  const long sb = (long)(slots ? slots[sq] : 0) * sstride;
  const int lo_min = max(0, p - (DF_W - 1));
  const int nctx = p - lo_min;
  const int lo_t_rel = max(0, p + t - (DF_W - 1)) - lo_min;
  const int total_tok = nctx + 8;
  const int ntiles_tot = (total_tok + 15) >> 4;
  const int t_per_sp = (ntiles_tot + splits - 1) / splits;
  const int tile_beg = sp * t_per_sp;
  const int tile_end = min(ntiles_tot, tile_beg + t_per_sp);

  df2_bf16x8 qf[8];
  const float* qp = q + (long)row * ldq + h * DF_HD;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    const float4 a0 = *(const float4*)(qp + kt * 16 + kh);
    const float4 a1 = *(const float4*)(qp + kt * 16 + kh + 4);
    qf[kt][0] = (__bf16)(a0.x * scale);
    qf[kt][1] = (__bf16)(a0.y * scale);
    qf[kt][2] = (__bf16)(a0.z * scale);
    qf[kt][3] = (__bf16)(a0.w * scale);
    qf[kt][4] = (__bf16)(a1.x * scale);
    qf[kt][5] = (__bf16)(a1.y * scale);
    qf[kt][6] = (__bf16)(a1.z * scale);
    qf[kt][7] = (__bf16)(a1.w * scale);
  }

  df2_f32x8 oa[8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) oa[dt][e] = 0.f;

  float mx = -INFINITY;
  float lsum = 0.f;
  const float* bkr = bk + (long)(sq * 8) * ldb;
  const float* bvr = bv + (long)(sq * 8) * ldb;
  const int lt = tid >> 3;
  const int lc = (tid & 7) * 16;

  auto fetch_kv = [&](int ti, uint4& ku0, uint4& ku1, uint4& vu0, uint4& vu1) {
    const int gj = ti * 16 + lt;
    if (gj < nctx) {
      const long rpos = (long)((lo_min + gj) & (DF_W - 1)) * DF_HD + lc;
      ku0 = *(const uint4*)(kr + sb + rpos);
      ku1 = *(const uint4*)(kr + sb + rpos + 8);
      vu0 = *(const uint4*)(vr + sb + rpos);
      vu1 = *(const uint4*)(vr + sb + rpos + 8);
    } else if (gj < total_tok) {
      const int bj = gj - nctx;
      const float* kp = bkr + (long)bj * ldb + lc;
      const float* vp = bvr + (long)bj * ldb + lc;
      auto pack2 = [](float a, float b) -> unsigned {
        unsigned short ha = df_f2bf_rne(a);
        unsigned short hb = df_f2bf_rne(b);
        return (unsigned)ha | ((unsigned)hb << 16);
      };
      ku0 = make_uint4(pack2(kp[0], kp[1]), pack2(kp[2], kp[3]), pack2(kp[4], kp[5]), pack2(kp[6], kp[7]));
      ku1 = make_uint4(pack2(kp[8], kp[9]), pack2(kp[10], kp[11]), pack2(kp[12], kp[13]), pack2(kp[14], kp[15]));
      vu0 = make_uint4(pack2(vp[0], vp[1]), pack2(vp[2], vp[3]), pack2(vp[4], vp[5]), pack2(vp[6], vp[7]));
      vu1 = make_uint4(pack2(vp[8], vp[9]), pack2(vp[10], vp[11]), pack2(vp[12], vp[13]), pack2(vp[14], vp[15]));
    } else {
      ku0 = make_uint4(0, 0, 0, 0); ku1 = make_uint4(0, 0, 0, 0);
      vu0 = make_uint4(0, 0, 0, 0); vu1 = make_uint4(0, 0, 0, 0);
    }
  };
  auto store_kv = [&](int buf, const uint4& ku0, const uint4& ku1, const uint4& vu0, const uint4& vu1) {
    *(uint4*)&sK[buf][lt][lc] = ku0;
    *(uint4*)&sK[buf][lt][lc + 8] = ku1;
    sVt[buf][lc + 0][lt] = (unsigned short)(vu0.x & 0xffffu); sVt[buf][lc + 1][lt] = (unsigned short)(vu0.x >> 16);
    sVt[buf][lc + 2][lt] = (unsigned short)(vu0.y & 0xffffu); sVt[buf][lc + 3][lt] = (unsigned short)(vu0.y >> 16);
    sVt[buf][lc + 4][lt] = (unsigned short)(vu0.z & 0xffffu); sVt[buf][lc + 5][lt] = (unsigned short)(vu0.z >> 16);
    sVt[buf][lc + 6][lt] = (unsigned short)(vu0.w & 0xffffu); sVt[buf][lc + 7][lt] = (unsigned short)(vu0.w >> 16);
    sVt[buf][lc + 8][lt] = (unsigned short)(vu1.x & 0xffffu); sVt[buf][lc + 9][lt] = (unsigned short)(vu1.x >> 16);
    sVt[buf][lc + 10][lt] = (unsigned short)(vu1.y & 0xffffu); sVt[buf][lc + 11][lt] = (unsigned short)(vu1.y >> 16);
    sVt[buf][lc + 12][lt] = (unsigned short)(vu1.z & 0xffffu); sVt[buf][lc + 13][lt] = (unsigned short)(vu1.z >> 16);
    sVt[buf][lc + 14][lt] = (unsigned short)(vu1.w & 0xffffu); sVt[buf][lc + 15][lt] = (unsigned short)(vu1.w >> 16);
  };

  if (tile_beg < tile_end) {
    uint4 ku0, ku1, vu0, vu1;
    fetch_kv(tile_beg, ku0, ku1, vu0, vu1);
    store_kv(0, ku0, ku1, vu0, vu1);
    df_lds_bar();

    for (int ti = tile_beg; ti < tile_end; ++ti) {
      const int buf = (ti - tile_beg) & 1;
      const bool more = (ti + 1) < tile_end;
      if (more) fetch_kv(ti + 1, ku0, ku1, vu0, vu1);

      const int j0 = ti * 16;
      df2_f32x8 s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        df2_bf16x8 kf = __builtin_bit_cast(df2_bf16x8, *(const uint4*)&sK[buf][q_local][kt * 16 + kh]);
        s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kf, qf[kt], s);
      }

      float tmx = -INFINITY;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int tok_j = j0 + kh + e;
        if (tok_j < lo_t_rel || tok_j >= total_tok) s[e] = -INFINITY;
        tmx = fmaxf(tmx, s[e]);
      }
      tmx = fmaxf(tmx, __shfl_xor(tmx, 16, 32));

      const float nmx = fmaxf(mx, tmx);
      const float alpha = (mx == -INFINITY || nmx == -INFINITY) ? 0.f : __expf(mx - nmx);
      lsum *= alpha;
#pragma unroll
      for (int dt = 0; dt < 8; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) oa[dt][e] *= alpha;
      mx = nmx;

      df2_bf16x8 pf;
      float psum = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float pv = (s[e] == -INFINITY) ? 0.f : __expf(s[e] - mx);
        psum += pv;
        pf[e] = (__bf16)pv;
      }
      psum += __shfl_xor(psum, 16, 32);
      lsum += psum;

#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        df2_bf16x8 vf = __builtin_bit_cast(df2_bf16x8, *(const uint4*)&sVt[buf][dt * 16 + q_local][kh]);
        oa[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vf, pf, oa[dt]);
      }
      if (more) {
        store_kv(buf ^ 1, ku0, ku1, vu0, vu1);
        df_lds_bar();
      }
    }
  }

  const long idx = ((long)row * 8 + h) * splits + sp;
  float* po = part_o + idx * DF_HD;
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    const int d0 = dt * 16 + kh;
    *(float4*)(po + d0) = make_float4(oa[dt][0], oa[dt][1], oa[dt][2], oa[dt][3]);
    *(float4*)(po + d0 + 4) = make_float4(oa[dt][4], oa[dt][5], oa[dt][6], oa[dt][7]);
  }
  if (kh == 0) {
    part_ml[idx * 2] = mx;
    part_ml[idx * 2 + 1] = lsum;
  }
}

extern "C" __global__ __launch_bounds__(256) void qw4_df2_attn_wmma_reduce(
    const float* __restrict__ part_o, const float* __restrict__ part_ml,
    float* __restrict__ o, int ldo, int splits) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int h = tid >> 5, lane = tid & 31;
  const long base = ((long)row * 8 + h) * splits;
  float mx = -INFINITY;
  for (int s = 0; s < splits; ++s) mx = fmaxf(mx, part_ml[(base + s) * 2]);
  float lsum = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s = 0; s < splits; ++s) {
    const float ms = part_ml[(base + s) * 2];
    const float ls = part_ml[(base + s) * 2 + 1];
    if (ls > 0.f) {
      const float w = __expf(ms - mx);
      lsum += ls * w;
      const float4 po = ((const float4*)(part_o + (base + s) * DF_HD))[lane];
      acc.x += po.x * w; acc.y += po.y * w; acc.z += po.z * w; acc.w += po.w * w;
    }
  }
  const float inv = 1.f / lsum;
  ((float4*)(o + (long)row * ldo + h * DF_HD))[lane] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

// QW4-W10a: Fused qw4_df2_attn_wmma_reduce + qw4_df2_rot128_q8 (K = 8 * 128 = 1024).
// Eliminates 5 launches and 5 global round-trips of `self.o` per draft round (bit-identical).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_attn_wmma_reduce_rot128_q8(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, int splits,
    const unsigned* __restrict__ sig, signed char* __restrict__ qa, float* __restrict__ sx,
    int* __restrict__ sa) {
  __shared__ float red_f[8];
  __shared__ int red_i[8];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int h = tid >> 5, lane = tid & 31;
  const long base = ((long)row * 8 + h) * splits;
  float mx = -INFINITY;
  for (int s = 0; s < splits; ++s) mx = fmaxf(mx, part_ml[(base + s) * 2]);
  float lsum = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s = 0; s < splits; ++s) {
    const float ms = part_ml[(base + s) * 2];
    const float ls = part_ml[(base + s) * 2 + 1];
    if (ls > 0.f) {
      const float w = __expf(ms - mx);
      lsum += ls * w;
      const float4 po = ((const float4*)(part_o + (base + s) * DF_HD))[lane];
      acc.x += po.x * w; acc.y += po.y * w; acc.z += po.z * w; acc.w += po.w * w;
    }
  }
  const float inv = 1.f / lsum;
  const float xv[4] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
  const int h0 = h * 128 + lane * 4;
  const unsigned sb = sig ? (sig[h0 >> 5] >> (h0 & 31)) : 0u;
  float rot[4] = {
      (sb & 1u) ? -xv[0] : xv[0],
      (sb & 2u) ? -xv[1] : xv[1],
      (sb & 4u) ? -xv[2] : xv[2],
      (sb & 8u) ? -xv[3] : xv[3],
  };
  df_had128(rot, lane);
  float amax = fmaxf(fmaxf(fabsf(rot[0]), fabsf(rot[1])), fmaxf(fabsf(rot[2]), fabsf(rot[3])));
  amax = df_bmax256(amax, red_f);
  float sc = __fdiv_rn(amax, 127.0f);
  if (!(sc > 0.f)) sc = 1.f;
  const float inv_s = __fdiv_rn(1.0f, sc);
  int sum_q = 0;
  *(unsigned*)(qa + (long)row * 1024 + h0) = df_pack4_i8(rot, inv_s, sum_q);
  const int tot_q = df_bsum256_i(sum_q, red_i);
  if (tid == 0) {
    sx[row] = sc;
    sa[row] = tot_q;
  }
}

// QW4-W8c: 4-in-1 head prep: fuses qw4_df2_rows + qw4_df2_rms + qw4_df2_f2bf + fn_i8r_rot_q8_b128.
// grid (rows, 1, 1), 256 threads (16 half-waves = 16 had_128 groups covering DF_D=2048).
__device__ __forceinline__ float df_dxor(float v, int o) {
  const int x = __builtin_bit_cast(int, v);
  int y;
  switch (o) {
    case 8: y = __builtin_amdgcn_update_dpp(x, x, 0x168, 0xf, 0xf, false); break;
    case 4: y = __builtin_amdgcn_update_dpp(x, x, 0x164, 0xf, 0xf, false); break;
    case 2: y = __builtin_amdgcn_update_dpp(x, x, 0x162, 0xf, 0xf, false); break;
    default: y = __builtin_amdgcn_update_dpp(x, x, 0x161, 0xf, 0xf, false); break;
  }
  return __builtin_bit_cast(float, y);
}

extern "C" __global__ __launch_bounds__(256) void qw4_df2_rows_rms_rot128_q8(
    const float* __restrict__ hres, int k, const unsigned short* __restrict__ gain, float eps,
    const float* __restrict__ signs, float* __restrict__ out, signed char* __restrict__ q,
    float* __restrict__ qs) {
  __shared__ float red[8];
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const int src_row = (r / k) * 8 + 1 + (r % k);
  const int kb = tid * 8;
  const float* xr = hres + (long)src_row * DF_D + kb;
  const float4 x0 = *(const float4*)xr;
  const float4 x1 = *(const float4*)(xr + 4);
  float ss = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w
           + x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
  const float inv_rms = 1.0f / sqrtf(df_bsum256(ss, red) / (float)DF_D + eps);

  const uint4 gv = *(const uint4*)(gain + kb);
  const float4 s0 = *(const float4*)(signs + kb);
  const float4 s1 = *(const float4*)(signs + kb + 4);
  const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
  const unsigned short g16[8] = {
      (unsigned short)(gv.x & 0xffffu), (unsigned short)(gv.x >> 16),
      (unsigned short)(gv.y & 0xffffu), (unsigned short)(gv.y >> 16),
      (unsigned short)(gv.z & 0xffffu), (unsigned short)(gv.z >> 16),
      (unsigned short)(gv.w & 0xffffu), (unsigned short)(gv.w >> 16),
  };
  const float sg[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

  float yv[8];
  float v[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float y = (xv[e] * inv_rms) * df_bf2f(g16[e]);
    yv[e] = y;
    const float yb = df_bf2f(df_f2bf_rne(y));
    v[e] = yb * sg[e];
  }
  if (out) {
    float* op = out + (long)r * DF_D + kb;
    *(float4*)op = make_float4(yv[0], yv[1], yv[2], yv[3]);
    *(float4*)(op + 4) = make_float4(yv[4], yv[5], yv[6], yv[7]);
  }
  // Exact i8r::rot8_b128 (FWHT-128 + 128^-1/2 + amax/127 + rne int8 pack)
#pragma unroll
  for (int b = 0; b < 3; ++b) {
    const int h = 1 << b;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      if (!(e & h)) {
        const float a = v[e], c = v[e + h];
        v[e] = a + c;
        v[e + h] = a - c;
      }
  }
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const int h = 1 << b;
    const bool up = lane & h;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float o = df_dxor(v[e], h);
      v[e] = up ? o - v[e] : v[e] + o;
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) v[e] *= DF_INV128;
  float a = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) a = fmaxf(a, fabsf(v[e]));
#pragma unroll
  for (int d = 1; d < 16; d <<= 1) a = fmaxf(a, df_dxor(a, d));
  const float sc = a / 127.f;
  unsigned int w0 = 0, w1 = 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float c = sc > 0.f ? rintf(v[e] / sc) : 0.f;
    c = fminf(fmaxf(c, -127.f), 127.f);
    const unsigned int byte = ((unsigned int)((int)c) & 0xffu) << ((e & 3) * 8);
    if (e < 4) w0 |= byte; else w1 |= byte;
  }
  *(uint2*)(q + (long)r * DF_D + kb) = make_uint2(w0, w1);
  if ((lane & 15) == 0) qs[(long)r * (DF_D / 128) + (kb >> 7)] = sc;
}

// Wave 2B: pure DFlash2 FN119 GPU-side issue-ahead helpers.
// Exact IEEE-754 fp16 -> f32 matching `saber_mem::ple_tier::f16_to_f32` bit-for-bit without True16.
__device__ __forceinline__ float df_f16_to_f32(unsigned short h) {
  const unsigned s = ((unsigned)(h >> 15)) << 31;
  const unsigned e = (unsigned)((h >> 10) & 0x1fu);
  const unsigned m = (unsigned)(h & 0x3ffu);
  if (e == 0u) {
    if (m == 0u) return __uint_as_float(s);
    const float v = (float)m * (1.0f / 16777216.0f);
    return s ? -v : v;
  }
  if (e == 31u) return __uint_as_float(s | 0x7f800000u | (m << 13));
  return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}

// Populate `dr.btab` (384 u32 words = BTAB 1536 B) directly from `fn119a_walk_w8`'s `walk_out`
// (`[n][16]` u32) and host-staged `meta` (`[n][8]` u32 = [pos0, ctx_slot, cp_lo, cp_hi, cp_pos,
// cp_invt, cp_tk, 0]). If any sequence was refused by the device walk (`walk_out[s*16 + 0] != 0`),
// leaves ALL `T_ASLOT` = -1 (zero DF2 KV ring mutation) and sets dummy anchor 0 so `bgraphs` keeps
// TP=2 `ipc.ctr` in strict lockstep until `Cmd::Commit { redo: true }` discards and re-runs.
// grid (1, 1, 1), 256 threads.
extern "C" __global__ __launch_bounds__(256) void qw4_df2_prep_ahead(
    const unsigned* __restrict__ walk_out, const unsigned* __restrict__ meta,
    unsigned* __restrict__ btab, int n, int w) {
  const int tid = threadIdx.x;
  btab[tid] = 0u;
  if (tid + 256 < 384) btab[tid + 256] = 0u;
  if (tid < 64) btab[256 + tid] = 0xffffffffu;  // T_ASLOT[0..64] = -1
  __syncthreads();
  if (tid == 0) {
    bool refused = false;
    for (int s = 0; s < n; ++s) {
      if (walk_out[s * 16] != 0u) refused = true;
    }
    for (int s = 0; s < n; ++s) {
      const unsigned pos0 = meta[s * 8 + 0];
      const unsigned ctx_slot = meta[s * 8 + 1];
      if (refused) {
        btab[s] = pos0;            // T_POS
        btab[8 + s] = ctx_slot;    // T_SLOT
        btab[16 + s * 16] = 0u;    // T_PTOKS[s][0]
        btab[184 + s] = 0u;        // T_ANCH[s]
      } else {
        const unsigned acc = walk_out[s * 16 + 1];
        const unsigned last = walk_out[s * 16 + 3 + acc];
        const unsigned next_pos = pos0 + acc + 1u;
        btab[s] = next_pos;        // T_POS
        btab[8 + s] = ctx_slot;    // T_SLOT
        btab[16 + s * 16] = last;  // T_PTOKS[s][0]
        btab[184 + s] = last;      // T_ANCH[s]
        const unsigned cp_invt = meta[s * 8 + 5];
        if (cp_invt != 0u) {
          btab[144 + s * 5 + 0] = meta[s * 8 + 2];
          btab[144 + s * 5 + 1] = meta[s * 8 + 3];
          btab[144 + s * 5 + 2] = meta[s * 8 + 4] + acc + 1u;
          btab[144 + s * 5 + 3] = cp_invt;
          btab[144 + s * 5 + 4] = meta[s * 8 + 6];
        }
        for (int t = 0; t < w; ++t) {
          const int r = s * w + t;
          btab[192 + r] = pos0 + (unsigned)t;                                // T_APOS
          btab[256 + r] = ((unsigned)t <= acc) ? ctx_slot : 0xffffffffu;     // T_ASLOT
          btab[320 + r] = (unsigned)r;                                       // T_AROW
        }
      }
    }
  }
}

// Dequantize `n` anchor rows from pinned UVA int8row embedding table (`emb_q [V][2048]` u8 +
// `emb_sc [V]` fp16) into `out_bf16 [n][2048]` bf16. Exact match to `ple_tier::dequant_int8row`.
// grid (n, 1, 1), 256 threads (8 cols/thread).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_anch_emb_i8(
    const unsigned* __restrict__ anch_toks, const unsigned char* __restrict__ emb_q,
    const unsigned short* __restrict__ emb_sc, unsigned short* __restrict__ out_bf16, int n) {
  const int s = blockIdx.x;
  if (s >= n) return;
  const unsigned tok = anch_toks[s];
  const float sc = df_f16_to_f32(emb_sc[tok]);
  const unsigned char* src = emb_q + (size_t)tok * DF_D;
  unsigned short* dst = out_bf16 + (size_t)s * DF_D;
  const int c0 = threadIdx.x * 8;
  const uint2 qv = *(const uint2*)(src + c0);
  unsigned out4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned w = (i < 2) ? qv.x : qv.y;
    const int sh = (i & 1) * 16;
    const unsigned b0 = (w >> sh) & 0xffu;
    const unsigned b1 = (w >> (sh + 8)) & 0xffu;
    const unsigned short h0 = df_f2bf_rne(sc * ((float)b0 - 128.0f));
    const unsigned short h1 = df_f2bf_rne(sc * ((float)b1 - 128.0f));
    out4[i] = (unsigned)h0 | ((unsigned)h1 << 16);
  }
  *(uint4*)(dst + c0) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
}

// Dequantize next verify step's `bucket * w` rows directly from `dr.btab + T_PTOKS` (`[MB][16]`
// u32, where `ptoks[s*16 + 0]` is the anchor and `ptoks[s*16 + 1..w]` are the drafted tokens)
// from pinned UVA int8row embedding table into `out_bf16 [bucket * w][2048]` bf16.
// grid (bucket * w, 1, 1), 256 threads (8 cols/thread).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_vemb_i8(
    const unsigned* __restrict__ ptoks, const unsigned char* __restrict__ emb_q,
    const unsigned short* __restrict__ emb_sc, unsigned short* __restrict__ out_bf16, int n,
    int bucket, int w) {
  const int r = blockIdx.x;
  if (r >= bucket * w) return;
  const int s = r / w;
  const int t = r - s * w;
  const unsigned tok = (s < n) ? ptoks[s * 16 + t] : 0u;
  const float sc = df_f16_to_f32(emb_sc[tok]);
  const unsigned char* src = emb_q + (size_t)tok * DF_D;
  unsigned short* dst = out_bf16 + (size_t)r * DF_D;
  const int c0 = threadIdx.x * 8;
  const uint2 qv = *(const uint2*)(src + c0);
  unsigned out4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned wv = (i < 2) ? qv.x : qv.y;
    const int sh = (i & 1) * 16;
    const unsigned b0 = (wv >> sh) & 0xffu;
    const unsigned b1 = (wv >> (sh + 8)) & 0xffu;
    const unsigned short h0 = df_f2bf_rne(sc * ((float)b0 - 128.0f));
    const unsigned short h1 = df_f2bf_rne(sc * ((float)b1 - 128.0f));
    out4[i] = (unsigned)h0 | ((unsigned)h1 << 16);
  }
  *(uint4*)(dst + c0) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
}

// =========================================================================
// TP=1 D-Flash 2 KVH=2 / HQ=16 kernels (leaves all TP=2 symbols untouched)
// =========================================================================

// Fused 5-layer context K-norm + RoPE + bf16 K/V ring store for kvh_loc = 2 (TP=1).
// kv5: [M][DF_NL][4 * DF_HD] f32 (layer li: K0, K1, V0, V1).
// kc_all / vc_all: [DF_NL][nslots][2][WINDOW][DF_HD] bf16.
// grid (M, 5, 2), 64 lanes.
extern "C" __global__ __launch_bounds__(64) void qw4_df2_hnr_ring5_bf16_kvh2(
    const float* __restrict__ kv5, const unsigned short* __restrict__ kn5,
    unsigned short* __restrict__ kc_all, unsigned short* __restrict__ vc_all, long lstride,
    long sstride, const int* __restrict__ ppos, int div, const int* __restrict__ slots, float theta,
    float eps) {
  __shared__ float red[2];
  const int r = blockIdx.x;
  const int slot = slots ? slots[r] : 0;
  if (slot < 0) return;
  const int li = blockIdx.y;
  const int kvh = blockIdx.z;
  const int j = threadIdx.x;
  const int pos_i = ppos[r / div] + r % div;
  const float* kp = kv5 + (long)r * (DF_NL * 4 * DF_HD) + (long)(li * 4 + kvh) * DF_HD;
  const float* vp = kv5 + (long)r * (DF_NL * 4 * DF_HD) + (long)(li * 4 + 2 + kvh) * DF_HD;
  const unsigned short* gain = kn5 + (long)li * DF_HD;
  const float v1 = kp[j], v2 = kp[j + 64];
  float s = df_wsum32(v1 * v1 + v2 * v2);
  if ((j & 31) == 0) red[j >> 5] = s;
  __syncthreads();
  s = red[0] + red[1];
  const float inv = 1.0f / sqrtf(s / 128.0f + eps);
  const float y1 = (v1 * inv) * df_bf2f(gain[j]);
  const float y2 = (v2 * inv) * df_bf2f(gain[j + 64]);
  const float ang = (float)((double)pos_i * (theta == 1e7f ? DF_INV_FREQ[j] : pow((double)theta, -(double)j / 64.0)));
  float sn, c;
  __sincosf(ang, &sn, &c);
  const float k1 = y1 * c - y2 * sn;
  const float k2 = y2 * c + y1 * sn;
  const long dst = (long)li * lstride + (long)slot * sstride + (long)kvh * (DF_W * DF_HD) +
                   (long)(pos_i & (DF_W - 1)) * DF_HD;
  kc_all[dst + j] = df_f2bf_rne(k1);
  kc_all[dst + j + 64] = df_f2bf_rne(k2);
  vc_all[dst + j] = df_f2bf_rne(vp[j]);
  vc_all[dst + j + 64] = df_f2bf_rne(vp[j + 64]);
}

// TP=1 WMMA BF16 GQA-8 + 8-row-shared split-S attention for kvh_loc = 2, hq_loc = 16.
// grid (nseq, splits, 2), 128 lanes (20,992 B LDS -> 3 WGs/CU).
extern "C" __global__ __launch_bounds__(128) void qw4_df2_attn_wmma_split_kvh2(
    const float* __restrict__ q, int ldq, const unsigned short* __restrict__ kr,
    const unsigned short* __restrict__ vr, long sstride, const float* __restrict__ bk,
    const float* __restrict__ bv, int ldb, const int* __restrict__ ppos,
    const int* __restrict__ slots, float* __restrict__ part_o, float* __restrict__ part_ml,
    int splits, float scale) {
  __shared__ unsigned short sK[2][16][136];
  __shared__ unsigned short sVt[2][128][24];

  const int sq = blockIdx.x, sp = blockIdx.y, kvh = blockIdx.z;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int q_local = lane & 15;
  const int kh = (lane >> 4) * 8;
  const int q_idx = wave * 16 + q_local;
  const int t = q_idx >> 3;
  const int h_sub = q_idx & 7;
  const int h_global = kvh * 8 + h_sub;
  const int row = sq * 8 + t;

  const int p = ppos[sq];
  const long sb = (long)(slots ? slots[sq] : 0) * sstride + (long)kvh * (DF_W * DF_HD);
  const int lo_min = max(0, p - (DF_W - 1));
  const int nctx = p - lo_min;
  const int lo_t_rel = max(0, p + t - (DF_W - 1)) - lo_min;
  const int total_tok = nctx + 8;
  const int ntiles_tot = (total_tok + 15) >> 4;
  const int t_per_sp = (ntiles_tot + splits - 1) / splits;
  const int tile_beg = sp * t_per_sp;
  const int tile_end = min(ntiles_tot, tile_beg + t_per_sp);

  df2_bf16x8 qf[8];
  const float* qp = q + (long)row * ldq + h_global * DF_HD;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    const float4 a0 = *(const float4*)(qp + kt * 16 + kh);
    const float4 a1 = *(const float4*)(qp + kt * 16 + kh + 4);
    qf[kt][0] = (__bf16)(a0.x * scale);
    qf[kt][1] = (__bf16)(a0.y * scale);
    qf[kt][2] = (__bf16)(a0.z * scale);
    qf[kt][3] = (__bf16)(a0.w * scale);
    qf[kt][4] = (__bf16)(a1.x * scale);
    qf[kt][5] = (__bf16)(a1.y * scale);
    qf[kt][6] = (__bf16)(a1.z * scale);
    qf[kt][7] = (__bf16)(a1.w * scale);
  }

  df2_f32x8 oa[8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) oa[dt][e] = 0.f;

  float mx = -INFINITY;
  float lsum = 0.f;
  const float* bkr = bk + (long)(sq * 8) * ldb + kvh * DF_HD;
  const float* bvr = bv + (long)(sq * 8) * ldb + kvh * DF_HD;
  const int lt = tid >> 3;
  const int lc = (tid & 7) * 16;

  auto fetch_kv = [&](int ti, uint4& ku0, uint4& ku1, uint4& vu0, uint4& vu1) {
    const int gj = ti * 16 + lt;
    if (gj < nctx) {
      const long rpos = (long)((lo_min + gj) & (DF_W - 1)) * DF_HD + lc;
      ku0 = *(const uint4*)(kr + sb + rpos);
      ku1 = *(const uint4*)(kr + sb + rpos + 8);
      vu0 = *(const uint4*)(vr + sb + rpos);
      vu1 = *(const uint4*)(vr + sb + rpos + 8);
    } else if (gj < total_tok) {
      const int bj = gj - nctx;
      const float* kp = bkr + (long)bj * ldb + lc;
      const float* vp = bvr + (long)bj * ldb + lc;
      auto pack2 = [](float a, float b) -> unsigned {
        unsigned short ha = df_f2bf_rne(a);
        unsigned short hb = df_f2bf_rne(b);
        return (unsigned)ha | ((unsigned)hb << 16);
      };
      ku0 = make_uint4(pack2(kp[0], kp[1]), pack2(kp[2], kp[3]), pack2(kp[4], kp[5]), pack2(kp[6], kp[7]));
      ku1 = make_uint4(pack2(kp[8], kp[9]), pack2(kp[10], kp[11]), pack2(kp[12], kp[13]), pack2(kp[14], kp[15]));
      vu0 = make_uint4(pack2(vp[0], vp[1]), pack2(vp[2], vp[3]), pack2(vp[4], vp[5]), pack2(vp[6], vp[7]));
      vu1 = make_uint4(pack2(vp[8], vp[9]), pack2(vp[10], vp[11]), pack2(vp[12], vp[13]), pack2(vp[14], vp[15]));
    } else {
      ku0 = make_uint4(0, 0, 0, 0); ku1 = make_uint4(0, 0, 0, 0);
      vu0 = make_uint4(0, 0, 0, 0); vu1 = make_uint4(0, 0, 0, 0);
    }
  };
  auto store_kv = [&](int buf, const uint4& ku0, const uint4& ku1, const uint4& vu0, const uint4& vu1) {
    *(uint4*)&sK[buf][lt][lc] = ku0;
    *(uint4*)&sK[buf][lt][lc + 8] = ku1;
    sVt[buf][lc + 0][lt] = (unsigned short)(vu0.x & 0xffffu); sVt[buf][lc + 1][lt] = (unsigned short)(vu0.x >> 16);
    sVt[buf][lc + 2][lt] = (unsigned short)(vu0.y & 0xffffu); sVt[buf][lc + 3][lt] = (unsigned short)(vu0.y >> 16);
    sVt[buf][lc + 4][lt] = (unsigned short)(vu0.z & 0xffffu); sVt[buf][lc + 5][lt] = (unsigned short)(vu0.z >> 16);
    sVt[buf][lc + 6][lt] = (unsigned short)(vu0.w & 0xffffu); sVt[buf][lc + 7][lt] = (unsigned short)(vu0.w >> 16);
    sVt[buf][lc + 8][lt] = (unsigned short)(vu1.x & 0xffffu); sVt[buf][lc + 9][lt] = (unsigned short)(vu1.x >> 16);
    sVt[buf][lc + 10][lt] = (unsigned short)(vu1.y & 0xffffu); sVt[buf][lc + 11][lt] = (unsigned short)(vu1.y >> 16);
    sVt[buf][lc + 12][lt] = (unsigned short)(vu1.z & 0xffffu); sVt[buf][lc + 13][lt] = (unsigned short)(vu1.z >> 16);
    sVt[buf][lc + 14][lt] = (unsigned short)(vu1.w & 0xffffu); sVt[buf][lc + 15][lt] = (unsigned short)(vu1.w >> 16);
  };

  if (tile_beg < tile_end) {
    uint4 ku0, ku1, vu0, vu1;
    fetch_kv(tile_beg, ku0, ku1, vu0, vu1);
    store_kv(0, ku0, ku1, vu0, vu1);
    df_lds_bar();

    for (int ti = tile_beg; ti < tile_end; ++ti) {
      const int buf = (ti - tile_beg) & 1;
      const bool more = (ti + 1) < tile_end;
      if (more) fetch_kv(ti + 1, ku0, ku1, vu0, vu1);

      const int j0 = ti * 16;
      df2_f32x8 s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        df2_bf16x8 kf = __builtin_bit_cast(df2_bf16x8, *(const uint4*)&sK[buf][q_local][kt * 16 + kh]);
        s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kf, qf[kt], s);
      }

      float tmx = -INFINITY;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int tok_j = j0 + kh + e;
        if (tok_j < lo_t_rel || tok_j >= total_tok) s[e] = -INFINITY;
        tmx = fmaxf(tmx, s[e]);
      }
      tmx = fmaxf(tmx, __shfl_xor(tmx, 16, 32));

      const float nmx = fmaxf(mx, tmx);
      const float alpha = (mx == -INFINITY || nmx == -INFINITY) ? 0.f : __expf(mx - nmx);
      lsum *= alpha;
#pragma unroll
      for (int dt = 0; dt < 8; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) oa[dt][e] *= alpha;
      mx = nmx;

      df2_bf16x8 pf;
      float psum = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float pv = (s[e] == -INFINITY) ? 0.f : __expf(s[e] - mx);
        psum += pv;
        pf[e] = (__bf16)pv;
      }
      psum += __shfl_xor(psum, 16, 32);
      lsum += psum;

#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        df2_bf16x8 vf = __builtin_bit_cast(df2_bf16x8, *(const uint4*)&sVt[buf][dt * 16 + q_local][kh]);
        oa[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vf, pf, oa[dt]);
      }
      if (more) {
        store_kv(buf ^ 1, ku0, ku1, vu0, vu1);
        df_lds_bar();
      }
    }
  }

  const long idx = ((long)row * 16 + h_global) * splits + sp;
  float* po = part_o + idx * DF_HD;
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    const int d0 = dt * 16 + kh;
    *(float4*)(po + d0) = make_float4(oa[dt][0], oa[dt][1], oa[dt][2], oa[dt][3]);
    *(float4*)(po + d0 + 4) = make_float4(oa[dt][4], oa[dt][5], oa[dt][6], oa[dt][7]);
  }
  if (kh == 0) {
    part_ml[idx * 2] = mx;
    part_ml[idx * 2 + 1] = lsum;
  }
}

extern "C" __global__ __launch_bounds__(256) void qw4_df2_attn_wmma_reduce_kvh2(
    const float* __restrict__ part_o, const float* __restrict__ part_ml,
    float* __restrict__ o, int ldo, int splits) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int h = wave + p * 8;
    const long base = ((long)row * 16 + h) * splits;
    float mx = -INFINITY;
    for (int s = 0; s < splits; ++s) mx = fmaxf(mx, part_ml[(base + s) * 2]);
    float lsum = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < splits; ++s) {
      const float ms = part_ml[(base + s) * 2];
      const float ls = part_ml[(base + s) * 2 + 1];
      if (ls > 0.f) {
        const float w = __expf(ms - mx);
        lsum += ls * w;
        const float4 po = ((const float4*)(part_o + (base + s) * DF_HD))[lane];
        acc.x += po.x * w; acc.y += po.y * w; acc.z += po.z * w; acc.w += po.w * w;
      }
    }
    const float inv = 1.f / lsum;
    ((float4*)(o + (long)row * ldo + h * DF_HD))[lane] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
  }
}

// Fused qw4_df2_attn_wmma_reduce_kvh2 + qw4_df2_rot128_q8 (K = 16 * 128 = 2048).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_attn_wmma_reduce_rot128_q8_kvh2(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, int splits,
    const unsigned* __restrict__ sig, signed char* __restrict__ qa, float* __restrict__ sx,
    int* __restrict__ sa) {
  __shared__ float red_f[8];
  __shared__ int red_i[8];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31;
  float rot[2][4];
  float amax = 0.f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int h = wave + p * 8;
    const long base = ((long)row * 16 + h) * splits;
    float mx = -INFINITY;
    for (int s = 0; s < splits; ++s) mx = fmaxf(mx, part_ml[(base + s) * 2]);
    float lsum = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < splits; ++s) {
      const float ms = part_ml[(base + s) * 2];
      const float ls = part_ml[(base + s) * 2 + 1];
      if (ls > 0.f) {
        const float w = __expf(ms - mx);
        lsum += ls * w;
        const float4 po = ((const float4*)(part_o + (base + s) * DF_HD))[lane];
        acc.x += po.x * w; acc.y += po.y * w; acc.z += po.z * w; acc.w += po.w * w;
      }
    }
    const float inv = 1.f / lsum;
    const float xv[4] = {acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
    const int h0 = h * 128 + lane * 4;
    const unsigned sb = sig ? (sig[h0 >> 5] >> (h0 & 31)) : 0u;
    rot[p][0] = (sb & 1u) ? -xv[0] : xv[0];
    rot[p][1] = (sb & 2u) ? -xv[1] : xv[1];
    rot[p][2] = (sb & 4u) ? -xv[2] : xv[2];
    rot[p][3] = (sb & 8u) ? -xv[3] : xv[3];
    df_had128(rot[p], lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(rot[p][j]));
  }
  amax = df_bmax256(amax, red_f);
  float sc = __fdiv_rn(amax, 127.0f);
  if (!(sc > 0.f)) sc = 1.f;
  const float inv_s = __fdiv_rn(1.0f, sc);
  int sum_q = 0;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int h = wave + p * 8;
    const int h0 = h * 128 + lane * 4;
    *(unsigned*)(qa + (long)row * 2048 + h0) = df_pack4_i8(rot[p], inv_s, sum_q);
  }
  const int tot_q = df_bsum256_i(sum_q, red_i);
  if (tid == 0) {
    sx[row] = sc;
    sa[row] = tot_q;
  }
}

// ========================================================================= Track C1: GPU presence_penalty walk
// Bit-exact device draw + walk for pure DFlash2 w<=8 with positive presence_penalty (freq==0, rep==1, min_p==0).
// Compiled with -ffp-contract=off (same as flashnext_dstep / flashnext_ahead); reuses exact glibc expf,
// splitmix64/ocml noise with guard, sequential softmax, and exact post-penalty kth-largest top_k threshold.
#define DF2P_K 64
#define DF2P_WMAX 8
#define DF2P_SQ 16
#define DF2P_VOCAB 248320u
#define DF2P_PEN_WORDS 7760u
#define DF2P_GUARD 64.0
#define DF2P_NAN 1u
#define DF2P_HOST 2u
#define DF2P_TAIL 4u
#define DF2P_CEIL 8u
#define DF2P_GUARDF 16u
#define DF2P_TIMEOUT 32u
#define DF2P_SPIN_MAX 1000000000ull

__constant__ uint64_t df2p_exp_tab[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};

__device__ __noinline__ float df2p_expf(float x) {
  const uint32_t ux = __float_as_uint(x);
  const uint32_t abstop = (ux >> 20) & 0x7ffu;
  if (abstop >= (0x42b00000u >> 20)) {
    if (ux == 0xff800000u) return 0.0f;
    if (abstop >= (0x7f800000u >> 20)) return x + x;
    if (x > __uint_as_float(0x42b17217u)) return __uint_as_float(0x7f800000u);
    if (x < __uint_as_float(0xc2cff1b4u)) return 0.0f;
  }
  const double n = 32.0;
  const double inv = __longlong_as_double(0x3ff71547652b82fell) * n;
  const double c0 = __longlong_as_double(0x3fac6af84b912394ll) / n / n / n;
  const double c1 = __longlong_as_double(0x3fcebfce50fac4f3ll) / n / n;
  const double c2 = __longlong_as_double(0x3fe62e42ff0c52d6ll) / n;
  const double shift = __longlong_as_double(0x4338000000000000ll);
  const double xd = (double)x;
  const double z = inv * xd;
  double kd = z + shift;
  const uint64_t ki = (uint64_t)__double_as_longlong(kd);
  kd = kd - shift;
  const double r = __builtin_fma(inv, xd, -kd);
  const uint64_t t = df2p_exp_tab[ki & 31u] + (ki << 47);
  const double s = __longlong_as_double((long long)t);
  const double zz = __builtin_fma(c0, r, c1);
  const double r2 = r * r;
  const double y0 = __builtin_fma(c2, r, 1.0);
  const double y = __builtin_fma(zz, r2, y0);
  return (float)(y * s);
}

__device__ __forceinline__ uint64_t df2p_mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  uint64_t z = x;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

__device__ float df2p_noise(uint64_t key, uint32_t id, uint32_t* guard) {
  const uint64_t bits = df2p_mix(key ^ df2p_mix((uint64_t)id));
  const double u = (double)((bits >> 11) + 1ull) * __longlong_as_double(0x3ca0000000000000ll);
  const double L = -log(u);
  const float f = (float)L;
  if (L != 0.0) {
    const double fd = (double)f;
    const double up = (double)__uint_as_float(__float_as_uint(f) + 1u);
    const double dn = f > 0.0f ? (double)__uint_as_float(__float_as_uint(f) - 1u) : 0.0;
    const double m_hi = 0.5 * (fd + up), m_lo = 0.5 * (fd + dn);
    const double ulp64 = fabs(L) * 2.220446049250313e-16;
    if (fabs(L - m_hi) <= DF2P_GUARD * ulp64 || fabs(L - m_lo) <= DF2P_GUARD * ulp64) *guard = 1u;
  }
  return f;
}

__device__ __forceinline__ uint32_t df2p_key(uint32_t fbits) {
  const uint32_t b = fbits >> 16;
  return (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
}

__device__ __forceinline__ uint32_t df2p_wave_or(uint32_t v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v |= __shfl_xor(v, o, 32);
  return v;
}

#define DF2P_WSYNC()                                       \
  do {                                                     \
    __builtin_amdgcn_wave_barrier();                       \
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront"); \
  } while (0)

__device__ void df2p_softmax(const float* v, float* e, float* p, float* s_sum, int lane) {
  float m = -INFINITY;
  for (int i = 0; i < DF2P_K; ++i) m = fmaxf(m, v[i]);
  if (!(m - m == 0.0f)) {
    p[lane] = 0.0f;
    p[lane + 32] = 0.0f;
    __builtin_amdgcn_wave_barrier();
    return;
  }
  e[lane] = df2p_expf(v[lane] - m);
  e[lane + 32] = df2p_expf(v[lane + 32] - m);
  DF2P_WSYNC();
  if (lane == 0) {
    float s = -0.0f;
    for (int i = 0; i < DF2P_K; ++i) s = s + e[i];
    *s_sum = s;
  }
  DF2P_WSYNC();
  const float s = *s_sum;
  p[lane] = __fdiv_rn(e[lane], s);
  p[lane + 32] = __fdiv_rn(e[lane + 32], s);
  DF2P_WSYNC();
}

template <bool TP2>
__device__ __forceinline__ void df2p_walk_body(
    const uint32_t* __restrict__ seam_a, const uint32_t* __restrict__ seam_b_or_win,
    const uint32_t* __restrict__ ctr, const uint32_t* __restrict__ rp,
    const uint32_t* __restrict__ sq, const uint32_t* __restrict__ pen_bits,
    uint32_t* __restrict__ out, uint32_t* __restrict__ rowout, int nseq, int rows_max) {
  __shared__ uint32_t s_id[DF2P_WMAX][DF2P_K];
  __shared__ float s_v[DF2P_WMAX][DF2P_K];
  __shared__ float s_e[DF2P_WMAX][DF2P_K];
  __shared__ float s_p[DF2P_WMAX][DF2P_K];
  __shared__ uint32_t s_ck[DF2P_WMAX][2 * DF2P_K];
  __shared__ uint32_t s_ci[DF2P_WMAX][2 * DF2P_K];
  __shared__ float s_sum[DF2P_WMAX];
  __shared__ float s_thr[DF2P_WMAX];
  __shared__ uint32_t s_tok[DF2P_WMAX], s_fl[DF2P_WMAX], s_to;
  if (threadIdx.x == 0) s_to = 0u;
  __syncthreads();
  const int b = blockIdx.x;
  if (b >= nseq) return;
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t* q = sq + (size_t)b * DF2P_SQ;
  const int w = (int)q[1];
  const int nd = (int)q[2];
  const float pres = __uint_as_float(q[10]);
  if (j < w) {
    const int row = (int)q[0] + j;
    const uint32_t* prm = rp + (size_t)row * 8;
    uint32_t* ids = s_id[j];
    float* v = s_v[j];
    float* e = s_e[j];
    float* p = s_p[j];
    uint32_t* ck = s_ck[j];
    uint32_t* ci = s_ci[j];
    const size_t srow = (size_t)prm[5];
    const uint32_t* ha = seam_a + srow * 2 * DF2P_K;
    if constexpr (TP2) {
      uint32_t* hb = const_cast<uint32_t*>(seam_b_or_win) +
                     (size_t)(ctr[0] & 1u) * (size_t)rows_max * 2 * DF2P_K + srow * 2 * DF2P_K;
      for (int c = lane; c < DF2P_K; c += 32) {
        ci[c] = ha[2 * c];
        ck[c] = ha[2 * c + 1];
        uint32_t wi = 0, wk = 0;
        unsigned long long spins = 0;
        while ((wi == 0u || wk == 0u) && spins < DF2P_SPIN_MAX) {
          wi = __hip_atomic_load(&hb[2 * c], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          wk = __hip_atomic_load(&hb[2 * c + 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          ++spins;
        }
        if (wi == 0u || wk == 0u) atomicOr(&s_to, 1u);
        ci[DF2P_K + c] = ~wi;
        ck[DF2P_K + c] = ~wk;
        __hip_atomic_store(&hb[2 * c], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&hb[2 * c + 1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      }
    } else {
      const uint32_t* hb = seam_b_or_win + srow * 2 * DF2P_K;
      for (int c = lane; c < 2 * DF2P_K; c += 32) {
        const uint32_t* h = c < DF2P_K ? ha + 2 * c : hb + 2 * (c - DF2P_K);
        ci[c] = h[0];
        ck[c] = h[1];
      }
    }
    DF2P_WSYNC();
    for (int c = lane; c < 2 * DF2P_K; c += 32) {
      const uint32_t kc = df2p_key(ck[c]), ic = ci[c];
      uint32_t rank = 0;
      for (int d = 0; d < 2 * DF2P_K; ++d) {
        const uint32_t kd = df2p_key(ck[d]), id = ci[d];
        rank += (kd > kc || (kd == kc && id < ic)) ? 1u : 0u;
      }
      if (rank < DF2P_K) {
        ids[rank] = ic;
        v[rank] = __uint_as_float(ck[c]);
      }
    }
    DF2P_WSYNC();
    uint32_t fl = (prm[4] & 2u) ? DF2P_HOST : 0u;
    {
      const float a = v[lane], c = v[lane + 32];
      const bool bad = !(a - a == 0.0f) || !(c - c == 0.0f);
      fl |= df2p_wave_or(bad ? DF2P_NAN : 0u);
    }
    const float floor_v = v[DF2P_K - 1];
    DF2P_WSYNC();
    if (pres > 0.0f && fl == 0u) {
      const uint32_t* pbits = pen_bits + (size_t)b * DF2P_PEN_WORDS;
      for (int c = lane; c < DF2P_K; c += 32) {
        const uint32_t id = ids[c];
        bool seen = (id < DF2P_VOCAB) && (((pbits[id >> 5]) >> (id & 31u)) & 1u);
        for (int d = 0; d < j && d < nd; ++d) {
          if (q[3 + d] == id) seen = true;
        }
        if (seen) v[c] = v[c] - pres;
      }
      DF2P_WSYNC();
    }
    uint32_t tok = ids[0];
    if ((prm[4] & 1u) && fl == 0u && pres > 0.0f) {
      if (lane == 0) {
        int best = 0;
        float bv = v[0];
        for (int i = 1; i < DF2P_K; ++i) {
          if (v[i] > bv) {
            bv = v[i];
            best = i;
          }
        }
        if (bv <= floor_v) s_fl[j] = DF2P_CEIL; else s_fl[j] = 0u;
        s_tok[j] = ids[best];
      }
      DF2P_WSYNC();
      fl |= s_fl[j];
      tok = s_tok[j];
    } else if (!(prm[4] & 1u) && fl == 0u) {
      const float T = __uint_as_float(prm[0]);
      const float top_p = __uint_as_float(prm[1]);
      const float min_p = __uint_as_float(prm[2]);
      const uint32_t top_k = prm[3];
      v[lane] = __fdiv_rn(v[lane], T);
      v[lane + 32] = __fdiv_rn(v[lane + 32], T);
      DF2P_WSYNC();
      const float ceiling = __fdiv_rn(floor_v, T);
      int tail = 0;
      if (min_p > 0.0f) {
        if (pres > 0.0f) {
          fl |= DF2P_HOST;
        } else {
          float mx = -INFINITY;
          for (int i = 0; i < DF2P_K; ++i) mx = fmaxf(mx, v[i]);
          tail = df2p_expf(ceiling - mx) < min_p ? 2 : (tail == 2 ? 2 : 1);
          df2p_softmax(v, e, p, &s_sum[j], lane);
          float pm = 0.0f;
          for (int i = 0; i < DF2P_K; ++i) pm = fmaxf(pm, p[i]);
          const float thr = pm * min_p;
          if (p[lane] < thr) v[lane] = -INFINITY;
          if (p[lane + 32] < thr) v[lane + 32] = -INFINITY;
          DF2P_WSYNC();
        }
      }
      if (fl == 0u && (prm[4] & 4u)) {
        float thr;
        if (top_k == 0u || top_k >= (uint32_t)DF2P_K) {
          thr = INFINITY;
          for (int i = 0; i < DF2P_K; ++i) thr = fminf(thr, v[i]);
        } else if (pres > 0.0f) {
          // Post-penalty v[0..64] is unsorted: find exact kth-largest without reordering v[]/ids[].
          for (int c = lane; c < DF2P_K; c += 32) {
            const float vc = v[c];
            uint32_t rk_desc = 0;
            for (int d = 0; d < DF2P_K; ++d)
              rk_desc += (v[d] > vc || (v[d] == vc && d < c)) ? 1u : 0u;
            if (rk_desc == top_k - 1u) s_thr[j] = vc;
          }
          DF2P_WSYNC();
          thr = s_thr[j];
        } else {
          thr = v[top_k - 1];
        }
        tail = thr > ceiling ? 2 : (tail == 2 ? 2 : 1);
        if (top_k != 0u && top_k < (uint32_t)DF2P_K) {
          DF2P_WSYNC();
          if (v[lane] < thr) v[lane] = -INFINITY;
          if (v[lane + 32] < thr) v[lane + 32] = -INFINITY;
          DF2P_WSYNC();
        }
      }
      if (fl == 0u && top_p < 1.0f) {
        if (tail != 2) {
          fl |= DF2P_TAIL;
        } else {
          uint32_t* rk = ci;
          for (int c = lane; c < DF2P_K; c += 32) {
            const float vc = v[c];
            uint32_t r = 0;
            for (int d = 0; d < DF2P_K; ++d) r += (v[d] < vc || (v[d] == vc && d < c)) ? 1u : 0u;
            rk[c] = r;
          }
          DF2P_WSYNC();
          uint32_t* ord = ck;
          for (int c = lane; c < DF2P_K; c += 32) ord[rk[c]] = (uint32_t)c;
          DF2P_WSYNC();
          const float mx = v[ord[DF2P_K - 1]];
          e[lane] = df2p_expf(v[lane] - mx);
          e[lane + 32] = df2p_expf(v[lane + 32] - mx);
          DF2P_WSYNC();
          if (lane == 0) {
            float s = 0.0f;
            for (int r = 0; r < DF2P_K; ++r) s += e[ord[r]];
            for (int i = 0; i < DF2P_K; ++i) p[i] = __fdiv_rn(e[i], s);
            const float cut = 1.0f - top_p;
            float cum = 0.0f;
            for (int r = 0; r < DF2P_K; ++r) {
              const uint32_t i = ord[r];
              cum += p[i];
              if (r + 1 != DF2P_K && cum <= cut) v[i] = -INFINITY;
            }
          }
          DF2P_WSYNC();
        }
      }
      if (fl == 0u && !(fl & DF2P_TAIL)) {
        const bool under = (v[lane] - v[lane] == 0.0f && v[lane] <= ceiling) ||
                           (v[lane + 32] - v[lane + 32] == 0.0f && v[lane + 32] <= ceiling);
        fl |= df2p_wave_or(under ? DF2P_CEIL : 0u);
      }
      if (fl == 0u) {
        df2p_softmax(v, e, p, &s_sum[j], lane);
        const uint64_t key = (uint64_t)prm[6] | ((uint64_t)prm[7] << 32);
        uint32_t g = 0;
        const float p0 = p[lane], p1 = p[lane + 32];
        const float e0 = df2p_noise(key, ids[lane], &g);
        uint32_t g0 = p0 > 0.0f ? g : 0u;
        g = 0;
        const float e1 = df2p_noise(key, ids[lane + 32], &g);
        uint32_t g1 = p1 > 0.0f ? g : 0u;
        fl |= df2p_wave_or((g0 | g1) ? DF2P_GUARDF : 0u);
        e[lane] = __fdiv_rn(p0, e0);
        e[lane + 32] = __fdiv_rn(p1, e1);
        DF2P_WSYNC();
        if (lane == 0) {
          int best = 0;
          float bs = -INFINITY;
          for (int i = 0; i < DF2P_K; ++i) {
            const float sc = e[i];
            if (sc > bs) {
              bs = sc;
              best = i;
            }
          }
          s_tok[j] = ids[best];
        }
        DF2P_WSYNC();
        tok = s_tok[j];
      }
    }
    if (lane == 0) {
      s_tok[j] = tok;
      s_fl[j] = fl;
      rowout[(size_t)row * 4] = tok;
      rowout[(size_t)row * 4 + 1] = fl;
      rowout[(size_t)row * 4 + 2] = ids[0];
      rowout[(size_t)row * 4 + 3] = 0u;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t* o = out + (size_t)b * 16;
    uint32_t sf = 0, n = 0;
    for (int r = 0; r < w; ++r) {
      sf |= s_fl[r];
      o[3 + r] = s_tok[r];
      ++n;
      if (r == nd || s_tok[r] != q[3 + r]) break;
    }
    o[11] = o[12] = 0u;
    for (int r = 0; r < w; ++r) o[11 + (r >> 2)] |= s_fl[r] << (8 * (r & 3));
    for (int r = (int)n; r < DF2P_WMAX; ++r) o[3 + r] = 0u;
    o[0] = sf | (s_to ? DF2P_TIMEOUT : 0u);
    o[1] = n - 1u;
    o[2] = n;
    o[13] = o[14] = o[15] = 0u;
  }
}

extern "C" __global__ __launch_bounds__(32 * DF2P_WMAX) void qw4_df2_walk_w8_pen(
    const uint32_t* __restrict__ seam_a, uint32_t* __restrict__ win,
    const uint32_t* __restrict__ ctr, const uint32_t* __restrict__ rp,
    const uint32_t* __restrict__ sq, const uint32_t* __restrict__ pen_bits,
    uint32_t* __restrict__ out, uint32_t* __restrict__ rowout, int nseq, int rows_max) {
  df2p_walk_body<true>(seam_a, win, ctr, rp, sq, pen_bits, out, rowout, nseq, rows_max);
}

extern "C" __global__ __launch_bounds__(32 * DF2P_WMAX) void qw4_df2_draw_walk_w8_pen(
    const uint32_t* __restrict__ seam_a, const uint32_t* __restrict__ seam_b,
    const uint32_t* __restrict__ rp, const uint32_t* __restrict__ sq,
    const uint32_t* __restrict__ pen_bits, uint32_t* __restrict__ out,
    uint32_t* __restrict__ rowout, int nseq) {
  df2p_walk_body<false>(seam_a, seam_b, nullptr, rp, sq, pen_bits, out, rowout, nseq, 0);
}




