#!/usr/bin/env python3
"""Generate Flash-Next (`qwen4_exp`, D=2560, G=160, CP=640, HQ=32, KVH=8, GQA=4, FF=7680) D-Flash 2
HIP kernels:
  - `crates/saber-kernels/hip/fn_df2.hip`     (derived from `qw4_df2.hip`)
  - `crates/saber-kernels/hip/fn_df2_tp2.hip` (derived from `qw4_df2_tp2.hip`)

Keeps every symbol name and kernarg ABI identical to `qw4_df2` / `qw4_df2_tp2` (aliased at runtime
when drafter `hidden_size == 2560`) so Qwen4-35B-A3B's shipped `.hsaco` objects stay byte-identical.

Usage:
  python3 tools/gen_fn_df2.py          # write both files
  python3 tools/gen_fn_df2.py --check  # exit 1 if stale
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HIP = os.path.join(os.path.dirname(HERE), "crates", "saber-kernels", "hip")


def replace_exact(src, old, new, count=1, label=""):
    n = src.count(old)
    assert n == count, f"{label}: expected {count} occurrences of {old[:80]!r}, found {n}"
    return src.replace(old, new)


FN_HNR_RING5_KVH4 = r'''
// 5. Flash-Next TP=2 fused 5-layer context K-norm + RoPE + bf16 K/V ring store for kvh_loc = 4.
// `kv5`: `[M][DF_NL * 8 * DF_HD]` f32 (layer li: K0..K3 at `li * 8 + kvh`, V0..V3 at `li * 8 + 4 + kvh`).
// `kc_all` / `vc_all`: `[DF_NL][nslots][4][WINDOW][DF_HD]` bf16.
// grid (M, 5, 4), 64 lanes.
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
  const int kvh = blockIdx.z;
  const int j = threadIdx.x;
  const int pos_i = ppos[r / div] + r % div;
  const float* kp = kv5 + (long)r * (DF_NL * 8 * DF_HD) + (long)(li * 8 + kvh) * DF_HD;
  const float* vp = kv5 + (long)r * (DF_NL * 8 * DF_HD) + (long)(li * 8 + 4 + kvh) * DF_HD;
  const unsigned short* gain = kn5 + (long)li * DF_HD;
  const float v1 = kp[j], v2 = kp[j + 64];
  float s = df_wsum32(v1 * v1 + v2 * v2);
  if ((j & 31) == 0) red[j >> 5] = s;
  __syncthreads();
  s = red[0] + red[1];
  const float inv = 1.0f / sqrtf(s / 128.0f + eps);
  const float y1 = (v1 * inv) * df_bf2f(gain[j]);
  const float y2 = (v2 * inv) * df_bf2f(gain[j + 64]);
  const float ang = (float)((double)pos_i * (theta == 1e4f ? DF_INV_FREQ_1E4[j] : theta == 1e7f ? DF_INV_FREQ[j] : pow((double)theta, -(double)j / 64.0)));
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
'''


FN_AR_CONV_RMS_2560 = r'''
// 10b. Flash-Next (D=2560 = 320 uint4s/row) lossless fused BF16 P2P AllReduce + 2-tap conv(side=1, acc=1)
// into `hres` + optional next RMSNorm into `out`. grid (M, 1, 1), 256 lanes (2 passes over 320 uint4s).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_ar_conv_rms(
    const float* __restrict__ src, unsigned int* __restrict__ peer_mb,
    const unsigned int* __restrict__ my_mb, unsigned* __restrict__ peer_flags,
    const unsigned* __restrict__ my_flags, unsigned* __restrict__ ctr, long slot_u32, int rank,
    const float* __restrict__ cf, const unsigned short* __restrict__ base,
    float* __restrict__ hres, const unsigned short* __restrict__ gain, float* __restrict__ out,
    float eps) {
  constexpr int NVEC = DF_D / 8;  // 320 uint4s per row
  __shared__ unsigned s_seq;
  __shared__ float red[8];
  const int r = blockIdx.x, t = r & 7, tid = threadIdx.x;
  const unsigned seq = sar::take_seq(ctr, r, &s_seq);
  const long slot_vec = (long)(seq & 1u) * (slot_u32 >> 2);
  const float4* s4 = (const float4*)src;
  uint4* p4 = (uint4*)peer_mb + slot_vec;
  uint4 pk[2];
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int idx = tid + pass * 256;
    if (idx < NVEC) {
      const long r_vec = (long)r * NVEC + idx;
      const float4 a0 = s4[2 * r_vec], a1 = s4[2 * r_vec + 1];
      pk[pass] = make_uint4(
          (unsigned)df_f2bf_rne(a0.x) | ((unsigned)df_f2bf_rne(a0.y) << 16),
          (unsigned)df_f2bf_rne(a0.z) | ((unsigned)df_f2bf_rne(a0.w) << 16),
          (unsigned)df_f2bf_rne(a1.x) | ((unsigned)df_f2bf_rne(a1.y) << 16),
          (unsigned)df_f2bf_rne(a1.z) | ((unsigned)df_f2bf_rne(a1.w) << 16));
      p4[r_vec] = pk[pass];
    }
  }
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
  const float* c = cf + (long)r * DF_CP + 2 * DF_G;
  float vals[2][8];
  float ss = 0.f;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int idx = tid + pass * 256;
    if (idx < NVEC) {
      const long r_vec = (long)r * NVEC + idx;
      const uint4 u = m4[r_vec];
      float xr[8];
      {
        const float al[8] = {
            __uint_as_float(pk[pass].x << 16), __uint_as_float(pk[pass].x & 0xffff0000u),
            __uint_as_float(pk[pass].y << 16), __uint_as_float(pk[pass].y & 0xffff0000u),
            __uint_as_float(pk[pass].z << 16), __uint_as_float(pk[pass].z & 0xffff0000u),
            __uint_as_float(pk[pass].w << 16), __uint_as_float(pk[pass].w & 0xffff0000u)};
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
        const long p_vec = r_vec - NVEC;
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
      const int h0 = idx * 8;
      const int g = idx >> 1;
      const float c0 = c[g];
      const float c1 = (t >= 1) ? c[DF_G + g] : 0.f;
      float* hr = hres + (long)r * DF_D + h0;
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
        vals[pass][e] = nv;
        ss = ss + nv * nv;
      }
    }
  }
  if (gain != nullptr && out != nullptr) {
    const float inv = 1.0f / sqrtf(df_bsum256(ss, red) / (float)DF_D + eps);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = tid + pass * 256;
      if (idx < NVEC) {
        const int h0 = idx * 8;
        float* o = out + (long)r * DF_D + h0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          o[e] = (vals[pass][e] * inv) * df_bf2f(gain[h0 + e]);
        }
      }
    }
  }
}
'''


FN_CONV_RMS_2560 = r'''
// 15. Flash-Next (D=2560 = 10 * 256) fused conv(side=1, acc=1) into `hres` + next RMSNorm into `out`.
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
  float vals[10];
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 10; ++e) {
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
    for (int e = 0; e < 10; ++e) {
      const int h = tid + e * 256;
      o[h] = (vals[e] * inv) * df_bf2f(gain[h]);
    }
  }
}
'''


FN_ATTN_WMMA_GQA4 = r'''
// Flash-Next TP=2 WMMA BF16 GQA-4 + 8-row-shared split-S attention for kvh_loc = 4, hq_loc = 16.
// 8 rows x 4 Q heads per KV head = 32 query vectors = 2 waves (64 lanes).
// grid (nseq, splits, 4), 64 lanes.
extern "C" __global__ __launch_bounds__(64) void qw4_df2_attn_wmma_split(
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
  const int t = q_idx >> 2;
  const int h_sub = q_idx & 3;
  const int h_global = kvh * 4 + h_sub;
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
  const int lt0 = tid >> 3;         // 0..7 (8 rows per pass)
  const int lc = (tid & 7) * 16;    // 8 threads cover 128 cols

  auto fetch_kv = [&](int ti, uint4 (&ku0)[2], uint4 (&ku1)[2], uint4 (&vu0)[2], uint4 (&vu1)[2]) {
#pragma unroll
    for (int p_ = 0; p_ < 2; ++p_) {
      const int lt = lt0 + p_ * 8;
      const int gj = ti * 16 + lt;
      if (gj < nctx) {
        const long rpos = (long)((lo_min + gj) & (DF_W - 1)) * DF_HD + lc;
        ku0[p_] = *(const uint4*)(kr + sb + rpos);
        ku1[p_] = *(const uint4*)(kr + sb + rpos + 8);
        vu0[p_] = *(const uint4*)(vr + sb + rpos);
        vu1[p_] = *(const uint4*)(vr + sb + rpos + 8);
      } else if (gj < total_tok) {
        const int bj = gj - nctx;
        const float* kp = bkr + (long)bj * ldb + lc;
        const float* vp = bvr + (long)bj * ldb + lc;
        auto pack2 = [](float a, float b) -> unsigned {
          unsigned short ha = df_f2bf_rne(a);
          unsigned short hb = df_f2bf_rne(b);
          return (unsigned)ha | ((unsigned)hb << 16);
        };
        ku0[p_] = make_uint4(pack2(kp[0], kp[1]), pack2(kp[2], kp[3]), pack2(kp[4], kp[5]), pack2(kp[6], kp[7]));
        ku1[p_] = make_uint4(pack2(kp[8], kp[9]), pack2(kp[10], kp[11]), pack2(kp[12], kp[13]), pack2(kp[14], kp[15]));
        vu0[p_] = make_uint4(pack2(vp[0], vp[1]), pack2(vp[2], vp[3]), pack2(vp[4], vp[5]), pack2(vp[6], vp[7]));
        vu1[p_] = make_uint4(pack2(vp[8], vp[9]), pack2(vp[10], vp[11]), pack2(vp[12], vp[13]), pack2(vp[14], vp[15]));
      } else {
        ku0[p_] = make_uint4(0, 0, 0, 0); ku1[p_] = make_uint4(0, 0, 0, 0);
        vu0[p_] = make_uint4(0, 0, 0, 0); vu1[p_] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store_kv = [&](int buf, const uint4 (&ku0)[2], const uint4 (&ku1)[2], const uint4 (&vu0)[2], const uint4 (&vu1)[2]) {
#pragma unroll
    for (int p_ = 0; p_ < 2; ++p_) {
      const int lt = lt0 + p_ * 8;
      *(uint4*)&sK[buf][lt][lc] = ku0[p_];
      *(uint4*)&sK[buf][lt][lc + 8] = ku1[p_];
      sVt[buf][lc + 0][lt] = (unsigned short)(vu0[p_].x & 0xffffu); sVt[buf][lc + 1][lt] = (unsigned short)(vu0[p_].x >> 16);
      sVt[buf][lc + 2][lt] = (unsigned short)(vu0[p_].y & 0xffffu); sVt[buf][lc + 3][lt] = (unsigned short)(vu0[p_].y >> 16);
      sVt[buf][lc + 4][lt] = (unsigned short)(vu0[p_].z & 0xffffu); sVt[buf][lc + 5][lt] = (unsigned short)(vu0[p_].z >> 16);
      sVt[buf][lc + 6][lt] = (unsigned short)(vu0[p_].w & 0xffffu); sVt[buf][lc + 7][lt] = (unsigned short)(vu0[p_].w >> 16);
      sVt[buf][lc + 8][lt] = (unsigned short)(vu1[p_].x & 0xffffu); sVt[buf][lc + 9][lt] = (unsigned short)(vu1[p_].x >> 16);
      sVt[buf][lc + 10][lt] = (unsigned short)(vu1[p_].y & 0xffffu); sVt[buf][lc + 11][lt] = (unsigned short)(vu1[p_].y >> 16);
      sVt[buf][lc + 12][lt] = (unsigned short)(vu1[p_].z & 0xffffu); sVt[buf][lc + 13][lt] = (unsigned short)(vu1[p_].z >> 16);
      sVt[buf][lc + 14][lt] = (unsigned short)(vu1[p_].w & 0xffffu); sVt[buf][lc + 15][lt] = (unsigned short)(vu1[p_].w >> 16);
    }
  };

  if (tile_beg < tile_end) {
    uint4 ku0[2], ku1[2], vu0[2], vu1[2];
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

extern "C" __global__ __launch_bounds__(256) void qw4_df2_attn_wmma_reduce(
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
'''


FN_EMB_I8_2560 = r'''
// Dequantize `n` anchor rows from pinned UVA int8row embedding table (`emb_q [V][2560]` u8 +
// `emb_sc [V]` fp16) into `out_bf16 [n][2560]` bf16. Exact match to `ple_tier::dequant_int8row`.
// grid (n, 1, 1), 256 threads (looping over D=2560 in 2048-col strides).
extern "C" __global__ __launch_bounds__(256) void qw4_df2_anch_emb_i8(
    const unsigned* __restrict__ anch_toks, const unsigned char* __restrict__ emb_q,
    const unsigned short* __restrict__ emb_sc, unsigned short* __restrict__ out_bf16, int n) {
  const int s = blockIdx.x;
  if (s >= n) return;
  const unsigned tok = anch_toks[s];
  const float sc = df_f16_to_f32(emb_sc[tok]);
  const unsigned char* src = emb_q + (size_t)tok * DF_D;
  unsigned short* dst = out_bf16 + (size_t)s * DF_D;
  for (int c0 = threadIdx.x * 8; c0 < DF_D; c0 += 2048) {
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
}

// Dequantize next verify step's `bucket * w` rows from pinned UVA int8row embedding table (`D=2560`).
// grid (bucket * w, 1, 1), 256 threads.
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
  for (int c0 = threadIdx.x * 8; c0 < DF_D; c0 += 2048) {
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
}
'''


def build_fn_df2():
    src = open(os.path.join(HIP, "qw4_df2.hip")).read()
    src = replace_exact(src, "#define DF_D 2048", "#define DF_D 2560", 1, "DF_D")
    src = replace_exact(src, "#define DF_G 128", "#define DF_G 160", 1, "DF_G")
    src = replace_exact(src, "#define DF_CP 512", "#define DF_CP 640", 1, "DF_CP")
    src = replace_exact(src, "#define DF_KVH 2  // QW4-DFP-A2: KV heads (the ring row)",
                        "#define DF_KVH 8  // Flash-Next DF2: 8 KV heads (GQA=4)", 1, "DF_KVH")
    src = replace_exact(src, "kvh = h >> 3", "kvh = h >> 2", 3, "GQA=4")
    first = src.index("\n") + 1
    header = (
        "// GENERATED by tools/gen_fn_df2.py from qw4_df2.hip -- do not edit.\n"
        "// Flash-Next (D=2560, G=160, CP=640, KVH=8, GQA=4) D-Flash 2 helper kernels.\n"
    )
    return header + src[first:]


def make_inv_freq_1e4():
    vals = [10000.0 ** (-j / 64.0) for j in range(64)]
    lines = ["__device__ static constexpr double DF_INV_FREQ_1E4[64] = {"]
    for i in range(0, 64, 4):
        lines.append("  " + ", ".join(f"{v:.17e}" for v in vals[i:i + 4]) + ",")
    lines.append("};")
    return "\n".join(lines)


def build_fn_df2_tp2():
    src = open(os.path.join(HIP, "qw4_df2_tp2.hip")).read()
    src = replace_exact(src, "#define DF_D 2048", "#define DF_D 2560", 1, "tp2 DF_D")
    src = replace_exact(src, "#define DF_G 128", "#define DF_G 160", 1, "tp2 DF_G")
    src = replace_exact(src, "#define DF_CP 512", "#define DF_CP 640", 1, "tp2 DF_CP")

    # Add precomputed DF_INV_FREQ_1E4 for Flash-Next drafter's rope_theta = 10000.
    anchor = "  2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07, 1.28639694493697462e-07,\n};"
    src = replace_exact(src, anchor, anchor + "\n\n" + make_inv_freq_1e4(), 1, "DF_INV_FREQ_1E4")

    # Fast path theta == 1e4f in qw4_df2_qkv_hnr (and kvh2).
    old_ang = "const float ang = (float)((double)pos_i * (theta == 1e7f ? DF_INV_FREQ[j] : pow((double)theta, -(double)j / 64.0)));"
    new_ang = "const float ang = (float)((double)pos_i * (theta == 1e4f ? DF_INV_FREQ_1E4[j] : theta == 1e7f ? DF_INV_FREQ[j] : pow((double)theta, -(double)j / 64.0)));"
    src = replace_exact(src, old_ang, new_ang, 3, "qkv_hnr theta 1e4")

    # Allow qw4_df2_i8_w8_mt_impl to handle any K % 128 == 0 (e.g. K=2560/3840/12800 -> ngrp=20/30/100).
    src = replace_exact(
        src,
        "  const int per = (K >> 7) / kw;\n  const int g0 = wave * per;\n  for (int g = 0; g < per; ++g) {\n    const int grp = g0 + g;",
        "  const int ngrp = K >> 7;\n  const int g0 = (ngrp * wave) / kw;\n  const int g1 = (ngrp * (wave + 1)) / kw;\n  for (int grp = g0; grp < g1; ++grp) {",
        1,
        "i8_w8_mt balanced K",
    )

    # Allow qw4_df2_conv_rot128_q8_n / silu_rot128_q8 / cat5_rot128_q8 to handle DF_D=2560, ff_loc=3840.
    src = replace_exact(
        src,
        "  float raw[2][4];\n#pragma unroll\n  for (int p = 0; p < 2; ++p) {\n    const int b = wave + p * 8;\n    const int h0 = b * 128 + lane * 4;",
        "  constexpr int NB = DF_D >> 7;\n  float raw[3][4];\n#pragma unroll\n  for (int p = 0; p < 3; ++p) {\n    const int b = wave + p * 8;\n    if (b >= NB) continue;\n    const int h0 = b * 128 + lane * 4;",
        1,
        "conv_rot128 raw",
    )
    src = replace_exact(
        src,
        "    float rot[2][4];\n    float amax = 0.f;\n#pragma unroll\n    for (int p = 0; p < 2; ++p) {\n      const int b = wave + p * 8;\n      const int h0 = b * 128 + lane * 4;",
        "    float rot[3][4];\n    float amax = 0.f;\n#pragma unroll\n    for (int p = 0; p < 3; ++p) {\n      const int b = wave + p * 8;\n      if (b >= NB) continue;\n      const int h0 = b * 128 + lane * 4;",
        1,
        "conv_rot128 rot",
    )
    src = replace_exact(
        src,
        "    signed char* dst = qa + (long)bi * x_bank_stride + (long)r * DF_D;\n#pragma unroll\n    for (int p = 0; p < 2; ++p) {\n      const int b = wave + p * 8;\n      const int h0 = b * 128 + lane * 4;\n      *(unsigned*)(dst + h0) = df_pack4_i8(rot[p], inv, sum_q);\n    }",
        "    signed char* dst = qa + (long)bi * x_bank_stride + (long)r * DF_D;\n#pragma unroll\n    for (int p = 0; p < 3; ++p) {\n      const int b = wave + p * 8;\n      if (b >= NB) continue;\n      const int h0 = b * 128 + lane * 4;\n      *(unsigned*)(dst + h0) = df_pack4_i8(rot[p], inv, sum_q);\n    }",
        1,
        "conv_rot128 store",
    )
    src = replace_exact(src, "  float rot[3][4];\n  float amax = 0.f;", "  float rot[4][4];\n  float amax = 0.f;", 1, "silu_rot128 rot4")
    src = replace_exact(
        src,
        "  constexpr int NB = 80; // 5 * 2048 / 128\n  constexpr int ITERS = NB / 8; // 10 blocks per wave -> 40 VGPRs cached (1 DRAM pass + 1 FWHT!)\n  float rv[ITERS][4];\n  float amax = 0.f;\n#pragma unroll\n  for (int it = 0; it < ITERS; ++it) {\n    const int b = wave + it * 8;\n    const int tap = b >> 4;\n    const int d0 = (b & 15) * 128 + lane * 4;",
        "  constexpr int NB = (5 * DF_D) >> 7; // 100\n  constexpr int ITERS = (NB + 7) >> 3; // 13\n  float rv[ITERS][4];\n  float amax = 0.f;\n#pragma unroll\n  for (int it = 0; it < ITERS; ++it) {\n    const int b = wave + it * 8;\n    if (b >= NB) continue;\n    const int tap = b / (DF_D >> 7);\n    const int d0 = (b - tap * (DF_D >> 7)) * 128 + lane * 4;",
        1,
        "cat5_rot128 pass1",
    )
    src = replace_exact(
        src,
        "  signed char* dst = qa + (long)r * (5 * DF_D);\n#pragma unroll\n  for (int it = 0; it < ITERS; ++it) {\n    const int b = wave + it * 8;\n    const int h0 = b * 128 + lane * 4;\n    *(unsigned*)(dst + h0) = df_pack4_i8(rv[it], inv, sum_q);\n  }",
        "  signed char* dst = qa + (long)r * (5 * DF_D);\n#pragma unroll\n  for (int it = 0; it < ITERS; ++it) {\n    const int b = wave + it * 8;\n    if (b >= NB) continue;\n    const int h0 = b * 128 + lane * 4;\n    *(unsigned*)(dst + h0) = df_pack4_i8(rv[it], inv, sum_q);\n  }",
        1,
        "cat5_rot128 pass2",
    )

    # Replace `qw4_df2_hnr_ring5_bf16` with kvh_loc = 4 version.
    s_ring = src.index('// 5. Fused 5-layer context K-norm')
    e_ring = src.index('// 6. Symmetric fine-grained P2P AllReduce')
    src = src[:s_ring] + FN_HNR_RING5_KVH4 + "\n" + src[e_ring:]

    # Replace `qw4_df2_ar_conv_rms` with D=2560 (320 uint4s/row) version.
    s_ar = src.index('// 10b. Lossless fused BF16 P2P AllReduce')
    e_ar = src.index('// 11. QW4-DF2 Phase 2 (WS-4b): 16-row bf16 GEMV')
    src = src[:s_ar] + FN_AR_CONV_RMS_2560 + "\n" + src[e_ar:]

    # Replace `qw4_df2_conv_rms` with D=2560 (10 * 256) version.
    s_cr = src.index('// 15. QW4-DF2 Phase 2b (WS-4c): Fused conv(side=1, acc=1)')
    e_cr = src.index('// 16. QW4-DF2 Phase 2b (WS-4c): 32-row bf16 GEMV')
    src = src[:s_cr] + FN_CONV_RMS_2560 + "\n" + src[e_cr:]

    # Replace `qw4_df2_attn_wmma_split` + `qw4_df2_attn_wmma_reduce` with GQA=4, kvh_loc=4, hq_loc=16.
    s_at = src.index('extern "C" __global__ __launch_bounds__(128) void qw4_df2_attn_wmma_split(')
    e_at = src.index('// QW4-W10a: Fused qw4_df2_attn_wmma_reduce + qw4_df2_rot128_q8')
    src = src[:s_at] + FN_ATTN_WMMA_GQA4 + "\n" + src[e_at:]

    # Replace `qw4_df2_anch_emb_i8` + `qw4_df2_vemb_i8` with D=2560 looping versions.
    s_em = src.index('// Dequantize `n` anchor rows from pinned UVA int8row')
    e_em = src.index('// =========================================================================\n// TP=1 D-Flash 2')
    src = src[:s_em] + FN_EMB_I8_2560 + "\n" + src[e_em:]

    header = (
        "// GENERATED by tools/gen_fn_df2.py from qw4_df2_tp2.hip -- do not edit.\n"
        "// Flash-Next (D=2560, G=160, CP=640, HQ=32, KVH=8, GQA=4, TP=2 hq_loc=16 kvh_loc=4) D-Flash 2 kernels.\n"
    )
    return header + src


def main():
    jobs = [
        ("fn_df2.hip", build_fn_df2()),
        ("fn_df2_tp2.hip", build_fn_df2_tp2()),
    ]
    bad = 0
    for name, out in jobs:
        p = os.path.join(HIP, name)
        if "--check" in sys.argv:
            cur = open(p).read() if os.path.exists(p) else ""
            if cur != out:
                print(f"STALE {name}")
                bad = 1
        else:
            with open(p, "w") as f:
                f.write(out)
            print(f"wrote {p} ({out.count(chr(10))} lines)")
    sys.exit(bad)


if __name__ == "__main__":
    main()
