// QW4-WP2b: `flashnext_hc141` at Qwen4-35B-A3B's HC geometry -- 4 streams x 2,048, rank 256 (17 column
// tiles, partial stride 272), the hc8 up group K / 4 = 64. The SAME source as the Flash-Next object
// (flashnext_hc141.hip, whose geometry block reads FN_GEOM_QW4); the symbol names are the Flash-Next
// object's, the geometry is the object's (saber_kernels::flashnext::hcgeom maps a model's
// (hc_count, hidden, lowrank) to these objects). Built with -ffp-contract=off (the parent's row).
#define FN_GEOM_QW4 1
#include "flashnext_hc141.hip"

// ============================================================================
// QW4-W9b: Single-launch 64-WG co-resident fused Decode HC Down + Up (M <= 16).
// Eliminates 81 inter-kernel drains/step, 24x redundant norm in fn131, and
// hid/rr/nw re-reads in fn141. Exact fn_silu in Phase 3a, fast_sigmoid in Phase 3b
// (< 1 BF16 ULP, 100% lossless). Safe on gfx1201 (64 CUs: 1 WG/CU co-resident).
// MODE: 0 = Mix (read src[m,W], no hid write), 1 = Expand (read src[m,H] x4, write hid),
//       2 = Combine/Final (read src[m,W] + blk[m,H] * gain, write hid).
// NINJ: 1 = compute wij -> inj_out, 0 = Final (skip wij).
// ============================================================================
__device__ __forceinline__ float qw4_hc_fast_sigmoid(float v) {
  return __builtin_amdgcn_rcpf(1.f + __expf(-v));
}

__device__ __forceinline__ uint2 qw4_hc_nt_u2(const void *p) {
  const unsigned long long v = __builtin_nontemporal_load((const unsigned long long *)p);
  return make_uint2((unsigned int)v, (unsigned int)(v >> 32));
}

__device__ __forceinline__ void qw4_hc_lds_bar() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void qw4_hc_grid_bar0(unsigned int *bar, unsigned int nwg) {
  // Agent-scope (L1<->L2) barrier: waits for local stores to reach L2 and invalidates L1 on exit,
  // without triggering a full L2->GDDR6 writeback (`__threadfence()`).
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
  __syncthreads();
  if (threadIdx.x == 0) {
    if (__hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == nwg - 1u) {
      __hip_atomic_store(bar, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      while (__hip_atomic_load(bar, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
        __builtin_amdgcn_s_sleep(1);
      }
    }
  }
  __syncthreads();
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

template <int MODE, int NINJ>
__device__ __forceinline__ void qw4_hc_du_64wg_body(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  __shared__ __attribute__((aligned(16))) union {
    float red[8][16][16];      // 8 KiB (Phase 2)
    __bf16 s_lora[16][FN_R];   // 8 KiB (Phase 3)
  } sm;
  __shared__ float s_wsum[8];
  __shared__ float s_up[4][16][32]; // 8 KiB (Phase 3 stream combine)

  const int wg = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int row = lane & 15, kh = (lane >> 4) * 8;

  // ---- Phase 1: 64 WGs = 4 streams x 16 rows. 1 uint4/thread = 2048 elems/WG.
  {
    const int s = wg >> 4, r = wg & 15;
    if (r < m) {
      const int col8 = tid * 8;
      FnVec8 xa, wn;
      wn.u4 = *(const uint4 *)(nw + s * FN_H + col8);
      float acc = 0.f;
      if constexpr (MODE == 1) {
        xa.u4 = *(const uint4 *)(src + (long)r * FN_H + col8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float v = (float)xa.h[j];
          acc = acc + v * v;
        }
        *(uint4 *)(hid + (long)r * FN_W + s * FN_H + col8) = xa.u4;
      } else if constexpr (MODE == 0) {
        xa.u4 = *(const uint4 *)(src + (long)r * FN_W + s * FN_H + col8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float v = (float)xa.h[j];
          acc = acc + v * v;
        }
      } else {
        const float gain = 2.f * fn_sigmoid((float)inj[(long)r * FN_NI + s] * 0.25f);
        FnVec8 xb;
        xa.u4 = *(const uint4 *)(src + (long)r * FN_W + s * FN_H + col8);
        xb.u4 = *(const uint4 *)(blk + (long)r * FN_H + col8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float v = bf((float)xa.h[j] + (float)xb.h[j] * gain);
          xa.h[j] = (__bf16)v;
          acc = acc + v * v;
        }
        *(uint4 *)(hid + (long)r * FN_W + s * FN_H + col8) = xa.u4;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) acc = acc + fn_dpp_xor(acc, o);
      if (lane == 0) s_wsum[wave] = acc;
      qw4_hc_lds_bar();
      const float tot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]))
                      + ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
      const float f = 1.f / sqrtf(tot / (float)FN_H + eps);
      FnVec8 a;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float tt = (float)xa.h[j] * f;
        a.h[j] = (__bf16)(tt + tt * (float)wn.h[j]);
      }
      *(uint4 *)(xnorm + ((long)s * 16 + r) * FN_H + col8) = a.u4;
    }
  }

  qw4_hc_grid_bar0(bar + 0, 64u);

  // ---- Phase 2: Down FP8 GEMM (64 WGs = 4 streams x 16 N-tiles, 8 waves x 256 K)
  {
    const int s = wg >> 4, tile = wg & 15;
    const int k0 = wave * 256;
    const int r_cl = min(row, m - 1);
    const __bf16 *ap = xnorm + ((long)s * 16 + r_cl) * FN_H + k0 + kh;
    const int n_row = tile * 16 + row;
    const unsigned char *cp = wdn + (long)n_row * FN_W + s * FN_H + k0 + kh;
    const float *sp = (const float *)(wdn + (long)FN_R * FN_W)
                    + (long)n_row * (FN_W / 128) + (s * FN_H + k0) / 128;
    const float sc0 = sp[0], sc1 = sp[1];
    uint2 cw[16];
    bf16x8 av[16];
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      cw[u] = qw4_hc_nt_u2(cp + u * 16);
      av[u] = *(const bf16x8 *)(ap + u * 16);
    }
    __builtin_amdgcn_sched_barrier(0);
    floatx8 acc = {0,0,0,0,0,0,0,0};
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      const float sc = (u < 8) ? sc0 : sc1;
      acc = vg_wmma(av[u], fn141_deq_nn(cw[u].x, cw[u].y, sc), acc);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) sm.red[wave][(lane >> 4) * 8 + e][lane & 15] = acc[e];
    qw4_hc_lds_bar();
    if (wave == 0) {
      const int col = tile * 16 + (lane & 15);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = (lane >> 4) * 8 + e;
        if (r < m) {
          part[((long)s * m + r) * FN_PSTR + col] =
              ((sm.red[0][r][lane & 15] + sm.red[1][r][lane & 15])
             + (sm.red[2][r][lane & 15] + sm.red[3][r][lane & 15]))
            + ((sm.red[4][r][lane & 15] + sm.red[5][r][lane & 15])
             + (sm.red[6][r][lane & 15] + sm.red[7][r][lane & 15]));
        }
      }
    }
    if constexpr (NINJ > 0) {
      if (tile == 0) {
        qw4_hc_lds_bar();
        const __bf16 *wp = wij + (long)min(row, FN_NI - 1) * FN_W + s * FN_H + k0 + kh;
        floatx8 iacc = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks)
          iacc = vg_wmma(*(const bf16x8 *)(ap + ks * 16), *(const bf16x8 *)(wp + ks * 16), iacc);
#pragma unroll
        for (int e = 0; e < 8; ++e) sm.red[wave][(lane >> 4) * 8 + e][lane & 15] = iacc[e];
        qw4_hc_lds_bar();
        if (wave == 0 && (lane & 15) < FN_NI) {
          const int col = FN_R + (lane & 15);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int r = (lane >> 4) * 8 + e;
            if (r < m) {
              part[((long)s * m + r) * FN_PSTR + col] =
                  ((sm.red[0][r][lane & 15] + sm.red[1][r][lane & 15])
                 + (sm.red[2][r][lane & 15] + sm.red[3][r][lane & 15]))
                + ((sm.red[4][r][lane & 15] + sm.red[5][r][lane & 15])
                 + (sm.red[6][r][lane & 15] + sm.red[7][r][lane & 15]));
            }
          }
        }
      }
    }
  }

  qw4_hc_grid_bar0(bar + 1, 64u);

  // ---- Phase 3a: Reduce 4 stream partials -> s_lora in LDS (exact fn_silu)
  for (int r = 0; r < m; ++r) {
    const float v = (part[((long)0 * m + r) * FN_PSTR + tid] + part[((long)1 * m + r) * FN_PSTR + tid])
                  + (part[((long)2 * m + r) * FN_PSTR + tid] + part[((long)3 * m + r) * FN_PSTR + tid]);
    sm.s_lora[r][tid] = (__bf16)fn_silu(bf(v) * 0.25f);
  }
  if constexpr (NINJ > 0) {
    if (wg == 0 && tid < m * FN_NI) {
      const int r = tid >> 2, c = tid & 3;
      const float v = (part[((long)0 * m + r) * FN_PSTR + FN_R + c] + part[((long)1 * m + r) * FN_PSTR + FN_R + c])
                    + (part[((long)2 * m + r) * FN_PSTR + FN_R + c] + part[((long)3 * m + r) * FN_PSTR + FN_R + c]);
      inj_out[(long)r * FN_NI + c] = (__bf16)bf(v);
    }
  }
  qw4_hc_lds_bar();

  // ---- Phase 3b: Up FP8 GEMM (64 WGs x 32 cols = 2048; 8 waves = 4 streams x 2 col-tiles)
  {
    const int s = wave & 3, ct = wave >> 2;
    const int c0 = wg * 32 + ct * 16;
    const long wn = (long)(s * FN_H + c0 + row);
    const unsigned char *cp = wup + wn * FN_R + kh;
    const float *sp = (const float *)(wup + (long)FN_W * FN_R) + wn * 4;
    const float sc0 = sp[0], sc1 = sp[1], sc2 = sp[2], sc3 = sp[3];
    const int r_cl = min(row, m - 1);
    const int out_c = ct * 16 + (lane & 15);
    uint2 cw[16];
    bf16x8 av[16];
    float xnv[8];
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      cw[u] = qw4_hc_nt_u2(cp + u * 16);
      av[u] = *(const bf16x8 *)(&sm.s_lora[r_cl][u * 16 + kh]);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rc = min((lane >> 4) * 8 + e, m - 1);
      xnv[e] = (float)xnorm[((long)s * 16 + rc) * FN_H + wg * 32 + out_c];
    }
    __builtin_amdgcn_sched_barrier(0);
    floatx8 acc = {0,0,0,0,0,0,0,0};
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      const float sc = (u < 4) ? sc0 : ((u < 8) ? sc1 : ((u < 12) ? sc2 : sc3));
      acc = vg_wmma(av[u], fn141_deq_nn(cw[u].x, cw[u].y, sc), acc);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = (lane >> 4) * 8 + e;
      if (r < m) {
        const float g = bf(acc[e]);
        s_up[s][r][out_c] = qw4_hc_fast_sigmoid(g) * xnv[e];
      }
    }
  }
  qw4_hc_lds_bar();
  for (int idx = tid; idx < m * 32; idx += 256) {
    const int r = idx >> 5, cc = idx & 31;
    const float a = (s_up[0][r][cc] + s_up[1][r][cc]) + (s_up[2][r][cc] + s_up[3][r][cc]);
    bi[(long)r * FN_H + wg * 32 + cc] = (__bf16)(a * 0.25f);
  }
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_mix_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_64wg_body<0, 1>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_expand_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_64wg_body<1, 1>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_combine_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_64wg_body<2, 1>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_final_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_64wg_body<2, 0>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

// ============================================================================
// QW4-W10b: Single-launch 64-WG fused Decode HC Down+Up MF=2 (m in 17..=32, Conc-4 & Conc-8).
// Reuses every dequantized FP8 weight fragment across both 16-row WMMA tiles (mf=0, mf=1),
// halving weight GDDR6 reads vs shipped 2-row-block fn131+fn141 (+361/+413 us/step on card 1).
// LDS: union(red[8][32][16] = 16 KiB, s_lora[32][256] = 16 KiB) + s_up[4][16][32] = 8 KiB -> 24 KiB.
// ============================================================================
template <int MODE, int NINJ>
__device__ __forceinline__ void qw4_hc_du_m32_body(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  __shared__ __attribute__((aligned(16))) union {
    float red[8][32][16];      // 16 KiB
    __bf16 s_lora[32][FN_R];   // 16 KiB
  } sm;
  __shared__ float s_wsum[8];
  __shared__ float s_up[4][16][32]; // 8 KiB (total 24 KiB)

  const int wg = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int row = lane & 15, kh = (lane >> 4) * 8;

  // ---- Phase 1: 64 WGs = 4 streams x 16 base rows, each WG handles r0 and r0 + 16
  {
    const int s = wg >> 4, r0 = wg & 15;
    const int col8 = tid * 8;
    FnVec8 wn;
    wn.u4 = *(const uint4 *)(nw + s * FN_H + col8);
#pragma unroll
    for (int mf = 0; mf < 2; ++mf) {
      const int r = r0 + mf * 16;
      if (r < m) {
        FnVec8 xa;
        float acc = 0.f;
        if constexpr (MODE == 1) {
          xa.u4 = *(const uint4 *)(src + (long)r * FN_H + col8);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float v = (float)xa.h[j];
            acc = acc + v * v;
          }
          *(uint4 *)(hid + (long)r * FN_W + s * FN_H + col8) = xa.u4;
        } else if constexpr (MODE == 0) {
          xa.u4 = *(const uint4 *)(src + (long)r * FN_W + s * FN_H + col8);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float v = (float)xa.h[j];
            acc = acc + v * v;
          }
        } else {
          const float gain = 2.f * fn_sigmoid((float)inj[(long)r * FN_NI + s] * 0.25f);
          FnVec8 xb;
          xa.u4 = *(const uint4 *)(src + (long)r * FN_W + s * FN_H + col8);
          xb.u4 = *(const uint4 *)(blk + (long)r * FN_H + col8);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float v = bf((float)xa.h[j] + (float)xb.h[j] * gain);
            xa.h[j] = (__bf16)v;
            acc = acc + v * v;
          }
          *(uint4 *)(hid + (long)r * FN_W + s * FN_H + col8) = xa.u4;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) acc = acc + fn_dpp_xor(acc, o);
        if (lane == 0) s_wsum[wave] = acc;
        qw4_hc_lds_bar();
        const float tot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]))
                        + ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
        const float f = 1.f / sqrtf(tot / (float)FN_H + eps);
        FnVec8 a;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float tt = (float)xa.h[j] * f;
          a.h[j] = (__bf16)(tt + tt * (float)wn.h[j]);
        }
        *(uint4 *)(xnorm + ((long)s * 32 + r) * FN_H + col8) = a.u4;
        if (mf == 0) qw4_hc_lds_bar();
      }
    }
  }

  qw4_hc_grid_bar0(bar + 0, 64u);

  // ---- Phase 2: Down FP8 GEMM (64 WGs, 2 chunks of 8 K-steps = 2x weight reuse, 0 spills)
  {
    const int s = wg >> 4, tile = wg & 15;
    const int k0 = wave * 256;
    const int r0_cl = min(row, m - 1);
    const int r1_cl = min(16 + row, m - 1);
    const __bf16 *ap0 = xnorm + ((long)s * 32 + r0_cl) * FN_H + k0 + kh;
    const __bf16 *ap1 = xnorm + ((long)s * 32 + r1_cl) * FN_H + k0 + kh;
    const int n_row = tile * 16 + row;
    const unsigned char *cp = wdn + (long)n_row * FN_W + s * FN_H + k0 + kh;
    const float *sp = (const float *)(wdn + (long)FN_R * FN_W)
                    + (long)n_row * (FN_W / 128) + (s * FN_H + k0) / 128;
    const float sc0 = sp[0], sc1 = sp[1];
    floatx8 acc0 = {0,0,0,0,0,0,0,0}, acc1 = {0,0,0,0,0,0,0,0};
#pragma unroll
    for (int base = 0; base < 16; base += 8) {
      uint2 cw[8];
      bf16x8 av0[8], av1[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        cw[u] = qw4_hc_nt_u2(cp + (base + u) * 16);
        av0[u] = *(const bf16x8 *)(ap0 + (base + u) * 16);
        av1[u] = *(const bf16x8 *)(ap1 + (base + u) * 16);
      }
      __builtin_amdgcn_sched_barrier(0);
      const float sc = (base == 0) ? sc0 : sc1;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const bf16x8 wf = fn141_deq_nn(cw[u].x, cw[u].y, sc);
        acc0 = vg_wmma(av0[u], wf, acc0);
        acc1 = vg_wmma(av1[u], wf, acc1);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      sm.red[wave][(lane >> 4) * 8 + e][lane & 15] = acc0[e];
      sm.red[wave][16 + (lane >> 4) * 8 + e][lane & 15] = acc1[e];
    }
    qw4_hc_lds_bar();
    if (wave == 0) {
      const int col = tile * 16 + (lane & 15);
#pragma unroll
      for (int mf = 0; mf < 2; ++mf)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = mf * 16 + (lane >> 4) * 8 + e;
          if (r < m) {
            part[((long)s * m + r) * FN_PSTR + col] =
                ((sm.red[0][r][lane & 15] + sm.red[1][r][lane & 15])
               + (sm.red[2][r][lane & 15] + sm.red[3][r][lane & 15]))
              + ((sm.red[4][r][lane & 15] + sm.red[5][r][lane & 15])
               + (sm.red[6][r][lane & 15] + sm.red[7][r][lane & 15]));
          }
        }
    }
    if constexpr (NINJ > 0) {
      if (tile == 0) {
        qw4_hc_lds_bar();
        const __bf16 *wp = wij + (long)min(row, FN_NI - 1) * FN_W + s * FN_H + k0 + kh;
        floatx8 iacc0 = {0,0,0,0,0,0,0,0}, iacc1 = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
          const bf16x8 wf = *(const bf16x8 *)(wp + ks * 16);
          iacc0 = vg_wmma(*(const bf16x8 *)(ap0 + ks * 16), wf, iacc0);
          iacc1 = vg_wmma(*(const bf16x8 *)(ap1 + ks * 16), wf, iacc1);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          sm.red[wave][(lane >> 4) * 8 + e][lane & 15] = iacc0[e];
          sm.red[wave][16 + (lane >> 4) * 8 + e][lane & 15] = iacc1[e];
        }
        qw4_hc_lds_bar();
        if (wave == 0 && (lane & 15) < FN_NI) {
          const int col = FN_R + (lane & 15);
#pragma unroll
          for (int mf = 0; mf < 2; ++mf)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const int r = mf * 16 + (lane >> 4) * 8 + e;
              if (r < m) {
                part[((long)s * m + r) * FN_PSTR + col] =
                    ((sm.red[0][r][lane & 15] + sm.red[1][r][lane & 15])
                   + (sm.red[2][r][lane & 15] + sm.red[3][r][lane & 15]))
                  + ((sm.red[4][r][lane & 15] + sm.red[5][r][lane & 15])
                   + (sm.red[6][r][lane & 15] + sm.red[7][r][lane & 15]));
              }
            }
        }
      }
    }
  }

  qw4_hc_grid_bar0(bar + 1, 64u);

  // ---- Phase 3a: Reduce 4 stream partials -> s_lora[0..m][0..256] in LDS
  for (int r = 0; r < m; ++r) {
    const float v = (part[((long)0 * m + r) * FN_PSTR + tid] + part[((long)1 * m + r) * FN_PSTR + tid])
                  + (part[((long)2 * m + r) * FN_PSTR + tid] + part[((long)3 * m + r) * FN_PSTR + tid]);
    sm.s_lora[r][tid] = (__bf16)fn_silu(bf(v) * 0.25f);
  }
  if constexpr (NINJ > 0) {
    if (wg == 0 && tid < m * FN_NI) {
      const int r = tid >> 2, c = tid & 3;
      const float v = (part[((long)0 * m + r) * FN_PSTR + FN_R + c] + part[((long)1 * m + r) * FN_PSTR + FN_R + c])
                    + (part[((long)2 * m + r) * FN_PSTR + FN_R + c] + part[((long)3 * m + r) * FN_PSTR + FN_R + c]);
      inj_out[(long)r * FN_NI + c] = (__bf16)bf(v);
    }
  }
  qw4_hc_lds_bar();

  // ---- Phase 3b: Up FP8 GEMM (64 WGs x 32 cols, 2 chunks of 8 steps = 2x weight reuse)
  const int s = wave & 3, ct = wave >> 2;
  const int c0 = wg * 32 + ct * 16;
  const long wn = (long)(s * FN_H + c0 + row);
  const unsigned char *cp = wup + wn * FN_R + kh;
  const float *sp = (const float *)(wup + (long)FN_W * FN_R) + wn * 4;
  const float sc0 = sp[0], sc1 = sp[1], sc2 = sp[2], sc3 = sp[3];
  const int r0_cl = min(row, m - 1);
  const int r1_cl = min(16 + row, m - 1);
  const int out_c = ct * 16 + (lane & 15);
  floatx8 acc0 = {0,0,0,0,0,0,0,0}, acc1 = {0,0,0,0,0,0,0,0};
#pragma unroll
  for (int base = 0; base < 16; base += 8) {
    uint2 cw[8];
    bf16x8 av0[8], av1[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      cw[u] = qw4_hc_nt_u2(cp + (base + u) * 16);
      av0[u] = *(const bf16x8 *)(&sm.s_lora[r0_cl][(base + u) * 16 + kh]);
      av1[u] = *(const bf16x8 *)(&sm.s_lora[r1_cl][(base + u) * 16 + kh]);
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int st = base + u;
      const float sc = (st < 4) ? sc0 : ((st < 8) ? sc1 : ((st < 12) ? sc2 : sc3));
      const bf16x8 wf = fn141_deq_nn(cw[u].x, cw[u].y, sc);
      acc0 = vg_wmma(av0[u], wf, acc0);
      acc1 = vg_wmma(av1[u], wf, acc1);
    }
    __builtin_amdgcn_sched_barrier(0);
  }
  // Epilogue pass 0: rows 0..16
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = (lane >> 4) * 8 + e;
    if (r < m) {
      const float g = bf(acc0[e]);
      const float xn = (float)xnorm[((long)s * 32 + r) * FN_H + wg * 32 + out_c];
      s_up[s][r][out_c] = qw4_hc_fast_sigmoid(g) * xn;
    }
  }
  qw4_hc_lds_bar();
  const int m0_rows = min(16, m);
  for (int idx = tid; idx < m0_rows * 32; idx += 256) {
    const int r = idx >> 5, cc = idx & 31;
    const float a = (s_up[0][r][cc] + s_up[1][r][cc]) + (s_up[2][r][cc] + s_up[3][r][cc]);
    bi[(long)r * FN_H + wg * 32 + cc] = (__bf16)(a * 0.25f);
  }
  qw4_hc_lds_bar();
  // Epilogue pass 1: rows 16..m
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int rl = (lane >> 4) * 8 + e, r = 16 + rl;
    if (r < m) {
      const float g = bf(acc1[e]);
      const float xn = (float)xnorm[((long)s * 32 + r) * FN_H + wg * 32 + out_c];
      s_up[s][rl][out_c] = qw4_hc_fast_sigmoid(g) * xn;
    }
  }
  qw4_hc_lds_bar();
  const int m1_rows = max(0, m - 16);
  for (int idx = tid; idx < m1_rows * 32; idx += 256) {
    const int rl = idx >> 5, cc = idx & 31;
    const float a = (s_up[0][rl][cc] + s_up[1][rl][cc]) + (s_up[2][rl][cc] + s_up[3][rl][cc]);
    bi[(long)(16 + rl) * FN_H + wg * 32 + cc] = (__bf16)(a * 0.25f);
  }
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_m32_mix_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_m32_body<0, 1>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_m32_expand_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_m32_body<1, 1>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_m32_combine_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_m32_body<2, 1>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_m32_final_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_m32_body<2, 0>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

// Multi-row MF=4 (m in 33..=64) fused HC Down+Up: 4 chunks of 4 K-steps = 4x NT FP8 weight reuse,
// 40 KiB LDS, 0 spills, single 64-WG launch for high-concurrency decode.
template <int MODE, int NINJ>
__device__ __forceinline__ void qw4_hc_du_m64_body(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  __shared__ union {
    float red[8][64][16];
    __bf16 s_lora[64][FN_R];
  } sm;
  __shared__ float s_up[4][16][32];
  __shared__ float s_wsum[8];

  const int wg = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31;
  const int row = lane & 15, kh = (lane >> 4) * 8;

  // ---- Phase 1: 64 WGs = 4 streams x 16 base rows, each WG handles r0 + {0,16,32,48}
  {
    const int s = wg >> 4, r0 = wg & 15;
    const int col8 = tid * 8;
    FnVec8 wn;
    wn.u4 = *(const uint4 *)(nw + s * FN_H + col8);
#pragma unroll
    for (int mf = 0; mf < 4; ++mf) {
      const int r = r0 + mf * 16;
      if (r < m) {
        FnVec8 xa;
        float acc = 0.f;
        if constexpr (MODE == 1) {
          xa.u4 = *(const uint4 *)(src + (long)r * FN_H + col8);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float v = (float)xa.h[j];
            acc = acc + v * v;
          }
          *(uint4 *)(hid + (long)r * FN_W + s * FN_H + col8) = xa.u4;
        } else if constexpr (MODE == 0) {
          xa.u4 = *(const uint4 *)(src + (long)r * FN_W + s * FN_H + col8);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float v = (float)xa.h[j];
            acc = acc + v * v;
          }
        } else {
          const float gain = 2.f * fn_sigmoid((float)inj[(long)r * FN_NI + s] * 0.25f);
          FnVec8 xb;
          xa.u4 = *(const uint4 *)(src + (long)r * FN_W + s * FN_H + col8);
          xb.u4 = *(const uint4 *)(blk + (long)r * FN_H + col8);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float v = bf((float)xa.h[j] + (float)xb.h[j] * gain);
            xa.h[j] = (__bf16)v;
            acc = acc + v * v;
          }
          *(uint4 *)(hid + (long)r * FN_W + s * FN_H + col8) = xa.u4;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) acc = acc + fn_dpp_xor(acc, o);
        if (lane == 0) s_wsum[wave] = acc;
        qw4_hc_lds_bar();
        const float tot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]))
                        + ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
        const float f = 1.f / sqrtf(tot / (float)FN_H + eps);
        FnVec8 a;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float tt = (float)xa.h[j] * f;
          a.h[j] = (__bf16)(tt + tt * (float)wn.h[j]);
        }
        *(uint4 *)(xnorm + ((long)s * 64 + r) * FN_H + col8) = a.u4;
        if (mf < 3) qw4_hc_lds_bar();
      }
    }
  }

  qw4_hc_grid_bar0(bar + 0, 64u);

  // ---- Phase 2: Down FP8 GEMM (64 WGs, 4 chunks of 4 K-steps = 4x NT weight reuse, 0 spills)
  {
    const int s = wg >> 4, tile = wg & 15;
    const int k0 = wave * 256;
    const __bf16 *ap[4];
#pragma unroll
    for (int mf = 0; mf < 4; ++mf) {
      const int r_cl = min(mf * 16 + row, m - 1);
      ap[mf] = xnorm + ((long)s * 64 + r_cl) * FN_H + k0 + kh;
    }
    const int n_row = tile * 16 + row;
    const unsigned char *cp = wdn + (long)n_row * FN_W + s * FN_H + k0 + kh;
    const float *sp = (const float *)(wdn + (long)FN_R * FN_W)
                    + (long)n_row * (FN_W / 128) + (s * FN_H + k0) / 128;
    const float sc0 = sp[0], sc1 = sp[1];
    floatx8 acc[4];
#pragma unroll
    for (int mf = 0; mf < 4; ++mf) acc[mf] = {0,0,0,0,0,0,0,0};
#pragma unroll
    for (int base = 0; base < 16; base += 4) {
      uint2 cw[4];
      bf16x8 av[4][4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        cw[u] = qw4_hc_nt_u2(cp + (base + u) * 16);
#pragma unroll
        for (int mf = 0; mf < 4; ++mf) av[mf][u] = *(const bf16x8 *)(ap[mf] + (base + u) * 16);
      }
      __builtin_amdgcn_sched_barrier(0);
      const float sc = (base < 8) ? sc0 : sc1;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const bf16x8 wf = fn141_deq_nn(cw[u].x, cw[u].y, sc);
#pragma unroll
        for (int mf = 0; mf < 4; ++mf) acc[mf] = vg_wmma(av[mf][u], wf, acc[mf]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int mf = 0; mf < 4; ++mf)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        sm.red[wave][mf * 16 + (lane >> 4) * 8 + e][lane & 15] = acc[mf][e];
    qw4_hc_lds_bar();
    if (wave == 0) {
      const int col = tile * 16 + (lane & 15);
#pragma unroll
      for (int mf = 0; mf < 4; ++mf)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = mf * 16 + (lane >> 4) * 8 + e;
          if (r < m) {
            part[((long)s * m + r) * FN_PSTR + col] =
                ((sm.red[0][r][lane & 15] + sm.red[1][r][lane & 15])
               + (sm.red[2][r][lane & 15] + sm.red[3][r][lane & 15]))
              + ((sm.red[4][r][lane & 15] + sm.red[5][r][lane & 15])
               + (sm.red[6][r][lane & 15] + sm.red[7][r][lane & 15]));
          }
        }
    }
    if constexpr (NINJ > 0) {
      if (tile == 0) {
        qw4_hc_lds_bar();
        const __bf16 *wp = wij + (long)min(row, FN_NI - 1) * FN_W + s * FN_H + k0 + kh;
        floatx8 iacc[4];
#pragma unroll
        for (int mf = 0; mf < 4; ++mf) iacc[mf] = {0,0,0,0,0,0,0,0};
#pragma unroll 1
        for (int ks = 0; ks < 16; ++ks) {
          const bf16x8 wf = *(const bf16x8 *)(wp + ks * 16);
#pragma unroll
          for (int mf = 0; mf < 4; ++mf)
            iacc[mf] = vg_wmma(*(const bf16x8 *)(ap[mf] + ks * 16), wf, iacc[mf]);
        }
#pragma unroll
        for (int mf = 0; mf < 4; ++mf)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            sm.red[wave][mf * 16 + (lane >> 4) * 8 + e][lane & 15] = iacc[mf][e];
        qw4_hc_lds_bar();
        if (wave == 0 && (lane & 15) < FN_NI) {
          const int col = FN_R + (lane & 15);
#pragma unroll
          for (int mf = 0; mf < 4; ++mf)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const int r = mf * 16 + (lane >> 4) * 8 + e;
              if (r < m) {
                part[((long)s * m + r) * FN_PSTR + col] =
                    ((sm.red[0][r][lane & 15] + sm.red[1][r][lane & 15])
                   + (sm.red[2][r][lane & 15] + sm.red[3][r][lane & 15]))
                  + ((sm.red[4][r][lane & 15] + sm.red[5][r][lane & 15])
                   + (sm.red[6][r][lane & 15] + sm.red[7][r][lane & 15]));
              }
            }
        }
      }
    }
  }

  qw4_hc_grid_bar0(bar + 1, 64u);

  // ---- Phase 3a: Reduce 4 stream partials -> s_lora[0..m][0..256] in LDS
  for (int r = 0; r < m; ++r) {
    const float v = (part[((long)0 * m + r) * FN_PSTR + tid] + part[((long)1 * m + r) * FN_PSTR + tid])
                  + (part[((long)2 * m + r) * FN_PSTR + tid] + part[((long)3 * m + r) * FN_PSTR + tid]);
    sm.s_lora[r][tid] = (__bf16)fn_silu(bf(v) * 0.25f);
  }
  if constexpr (NINJ > 0) {
    if (wg == 0) {
      for (int idx = tid; idx < m * FN_NI; idx += 256) {
        const int r = idx >> 2, c = idx & 3;
        const float v = (part[((long)0 * m + r) * FN_PSTR + FN_R + c] + part[((long)1 * m + r) * FN_PSTR + FN_R + c])
                      + (part[((long)2 * m + r) * FN_PSTR + FN_R + c] + part[((long)3 * m + r) * FN_PSTR + FN_R + c]);
        inj_out[(long)r * FN_NI + c] = (__bf16)bf(v);
      }
    }
  }
  qw4_hc_lds_bar();

  // ---- Phase 3b: Up FP8 GEMM (64 WGs x 32 cols, 4 chunks of 4 steps = 4x NT weight reuse)
  const int s = wave & 3, ct = wave >> 2;
  const int c0 = wg * 32 + ct * 16;
  const long wn = (long)(s * FN_H + c0 + row);
  const unsigned char *cp = wup + wn * FN_R + kh;
  const float *sp = (const float *)(wup + (long)FN_W * FN_R) + wn * 4;
  const float sc0 = sp[0], sc1 = sp[1], sc2 = sp[2], sc3 = sp[3];
  int r_cl[4];
#pragma unroll
  for (int mf = 0; mf < 4; ++mf) r_cl[mf] = min(mf * 16 + row, m - 1);
  const int out_c = ct * 16 + (lane & 15);
  floatx8 acc[4];
#pragma unroll
  for (int mf = 0; mf < 4; ++mf) acc[mf] = {0,0,0,0,0,0,0,0};
#pragma unroll
  for (int base = 0; base < 16; base += 4) {
    uint2 cw[4];
    bf16x8 av[4][4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      cw[u] = qw4_hc_nt_u2(cp + (base + u) * 16);
#pragma unroll
      for (int mf = 0; mf < 4; ++mf)
        av[mf][u] = *(const bf16x8 *)(&sm.s_lora[r_cl[mf]][(base + u) * 16 + kh]);
    }
    __builtin_amdgcn_sched_barrier(0);
    const float sc = (base == 0) ? sc0 : ((base == 4) ? sc1 : ((base == 8) ? sc2 : sc3));
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const bf16x8 wf = fn141_deq_nn(cw[u].x, cw[u].y, sc);
#pragma unroll
      for (int mf = 0; mf < 4; ++mf) acc[mf] = vg_wmma(av[mf][u], wf, acc[mf]);
    }
    __builtin_amdgcn_sched_barrier(0);
  }
  // Epilogue: 4 passes of 16 rows reusing s_up[4][16][32]
#pragma unroll
  for (int mf = 0; mf < 4; ++mf) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rl = (lane >> 4) * 8 + e, r = mf * 16 + rl;
      if (r < m) {
        const float g = bf(acc[mf][e]);
        const float xn = (float)xnorm[((long)s * 64 + r) * FN_H + wg * 32 + out_c];
        s_up[s][rl][out_c] = qw4_hc_fast_sigmoid(g) * xn;
      }
    }
    qw4_hc_lds_bar();
    const int n_rows = min(16, max(0, m - mf * 16));
    for (int idx = tid; idx < n_rows * 32; idx += 256) {
      const int rl = idx >> 5, cc = idx & 31;
      const float a = (s_up[0][rl][cc] + s_up[1][rl][cc]) + (s_up[2][rl][cc] + s_up[3][rl][cc]);
      bi[(long)(mf * 16 + rl) * FN_H + wg * 32 + cc] = (__bf16)(a * 0.25f);
    }
    if (mf < 3) qw4_hc_lds_bar();
  }
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_m64_mix_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_m64_body<0, 1>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_m64_expand_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_m64_body<1, 1>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_m64_combine_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_m64_body<2, 1>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}

extern "C" __global__ __launch_bounds__(256) void qw4_hc_du_m64_final_h8(
    const __bf16 *__restrict__ src, const __bf16 *__restrict__ blk, const __bf16 *__restrict__ inj,
    __bf16 *__restrict__ hid, const __bf16 *__restrict__ nw,
    const unsigned char *__restrict__ wdn, const __bf16 *__restrict__ wij,
    const unsigned char *__restrict__ wup,
    float *__restrict__ part, unsigned int *__restrict__ bar,
    __bf16 *__restrict__ xnorm, __bf16 *__restrict__ inj_out,
    __bf16 *__restrict__ bi, int m, float eps) {
  qw4_hc_du_m64_body<2, 0>(src, blk, inj, hid, nw, wdn, wij, wup, part, bar, xnorm, inj_out, bi, m, eps);
}
#include "qw4_hc_bf16.h"
