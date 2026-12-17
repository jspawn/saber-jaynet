// Inkling 2 prefill attention, the INK-FAR restage of `ink_fa35_wm128` (docs/LEDGER.md INK-FAR). Saber's own.
//
//   ink_far_wm128 / ink_far_db128  the wm128 program (128 consecutive query rows of ONE sequence a
//       workgroup, 8 waves x 16 rows, keys in 32-key tiles on the global 32-key grid, every tile's
//       S = q . k WMMA chain, the band bias G = R . P (hi + lo), the online softmax in the log2 domain
//       and the PV WMMA chain in the SAME order with the SAME operands) restaged around it:
//         * LDS-only barriers: the two (wm) / one (db) workgroup barriers a tile fence LDS only (the
//           K / V tiles are read-only global data: the __syncthreads `global_inv` bought nothing);
//         * the LEAN address forms (ISA51 / INK-PFA: one page row a tile, the band-bias gather on one
//           per-lane base + constant offsets; the clamp never binds);
//         * mask-free interior tiles: a tile whose 32 keys every lane of the wave sees (j <= pos and
//           j >= the window floor, a wave ballot) skips the per-element select (the select returns v);
//         * p = v_exp_f32 (raw): exp2f differs only where the result is below 2^-126, which f16 rounds
//           to 0 for p and which the f32 row sum absorbs (l >= 1 once finite); the tile correction
//           keeps exp2f (a denormal corr would survive in o);
//         * V^T without the 8-key pad: its 4 16-byte chunks a row XOR-swizzled by (d >> 2) & 3
//           (bank-conflict-free b128 reads), LDS 45,568 -> 43,520 B = 3 workgroups a WGP (was 2);
//         * db: the K / V^T tiles double-buffered (ONE barrier a tile; 60,416 B LDS = 2 a WGP).
//       Byte-equal to ink_fa35_wm128 by construction. Grid [ceil(T / 128), H], 256 threads, the
//       shipped fa35 argument list.
#include <hip/hip_runtime.h>

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

#define FR_HD 128
#define FR_PAGE 64
#define FR_KT 32
#define FR_KS_LD 136   // bf16 stride of a staged K row (128 + 8), as wm128
#define FR_VT_LD 32    // f16 stride of a staged V^T row (32 keys, chunk-swizzled, no pad)
#define FR_G_LD 52     // f32 stride of a G row (48 distances + 4), as wm128

__device__ __forceinline__ unsigned short fr_bf_rne(float x) {
  const unsigned u = __builtin_bit_cast(unsigned, x);
  return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float fr_bf(unsigned short u) {
  return __builtin_bit_cast(float, static_cast<unsigned>(u) << 16);
}
// the workgroup barrier on LDS only (release / acquire at workgroup scope, local address space)
__device__ __forceinline__ void fr_lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
// V^T element (d, key) -> f16 index in one [128][32] buffer: chunk (key >> 3) ^ ((d >> 2) & 3)
__device__ __forceinline__ int fr_vt_idx(int d, int key) {
  return d * FR_VT_LD + ((((key >> 3) ^ (d >> 2)) & 3) << 3) + (key & 7);
}

template <bool DB>
__device__ __forceinline__ void far_body(
    const unsigned short* __restrict__ q, int ld_q, const unsigned short* __restrict__ k_pool,
    const unsigned short* __restrict__ v_pool, const int* __restrict__ table, int table_ld,
    const int* __restrict__ row_seq, const int* __restrict__ row_pos, const float* __restrict__ rp,
    int ld_rp, const unsigned short* __restrict__ P, const float* __restrict__ sink, int ld_sink,
    float* __restrict__ o, int ld_o, int T, int H, int KV, int extent, int window) {
  constexpr int NW = 8, NB = DB ? 2 : 1;
  __shared__ __attribute__((aligned(16))) unsigned short Ks[NB][FR_KT][FR_KS_LD];
  __shared__ __attribute__((aligned(16))) _Float16 Vt[NB][FR_HD * FR_VT_LD];
  __shared__ __attribute__((aligned(16))) float Gs[NW][16][FR_G_LD];
  constexpr int ROWS = 16 * NW, NT = 32 * NW, NC = (FR_KT * 16) / NT;
  const int tid = threadIdx.x, lane = tid & 31;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int l16 = lane & 15, hh = lane >> 4;
  const int h = blockIdx.y, kvh = h / (H / KV);
  const int C = KV * FR_HD;
  const int t0 = blockIdx.x * ROWS;
  const int tl = min(t0 + ROWS, T) - 1;
  const int sq = row_seq[t0];
  const int pos_first = row_pos[t0], pos_last = row_pos[tl];
  const int tw0 = t0 + 16 * w;
  const bool wlive = tw0 <= tl;
  const int r = min(tw0 + l16, tl);
  const int prow = row_pos[r];
  const int plo = window > 0 ? max(0, prow - window + 1) : 0;
  const int pw0 = row_pos[min(tw0, tl)], pw15 = row_pos[min(tw0 + 15, tl)];
  const int lw0 = window > 0 ? max(0, pw0 - window + 1) : 0;
  bf16x8 qf[8];
  {
    const uint4* qp = reinterpret_cast<const uint4*>(q + (long)r * ld_q + h * FR_HD + 8 * hh);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) qf[ks] = __builtin_bit_cast(bf16x8, qp[2 * ks]);
  }
  bf16x8 rhi, rlo;
  {
    unsigned short a[8], b[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float x = rp[(long)r * ld_rp + h * 16 + 8 * hh + e];
      a[e] = fr_bf_rne(x);
      b[e] = fr_bf_rne(x - fr_bf(a[e]));
    }
    rhi = __builtin_bit_cast(bf16x8, a);
    rlo = __builtin_bit_cast(bf16x8, b);
  }
  const float LOG2E = 1.4426950408889634f;
  const float scale = 0.08838834764831845f;
  float m = -INFINITY, l = 0.f;
  f32x8 oacc[8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) oacc[dt] = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int lo0 = window > 0 ? max(0, pos_first - window + 1) : 0;
  const int jbeg = lo0 & ~(FR_KT - 1);
  uint4 kr[NC], vr[NC];
  static_assert(FR_PAGE % FR_KT == 0 && NT % 16 == 0, "LEAN");
  const int kb = tid >> 4, pb = tid & 15;
  auto load = [&](int j0) {
    const long prow0 = (long)table[(long)sq * table_ld + j0 / FR_PAGE] * FR_PAGE + j0 % FR_PAGE;
    const unsigned short* kp = k_pool + (prow0 + kb) * C + kvh * FR_HD + pb * 8;
    const unsigned short* vp = v_pool + (prow0 + kb) * C + kvh * FR_HD + pb * 8;
#pragma unroll
    for (int i = 0; i < NC; ++i) {
      if (j0 + kb + (NT / 16) * i <= pos_last) {
        const long step = (long)((NT / 16) * i) * C;
        kr[i] = *reinterpret_cast<const uint4*>(kp + step);
        vr[i] = *reinterpret_cast<const uint4*>(vp + step);
      } else {
        kr[i] = uint4{0u, 0u, 0u, 0u};
        vr[i] = uint4{0u, 0u, 0u, 0u};
      }
    }
  };
  auto store = [&](int b) {
#pragma unroll
    for (int i = 0; i < NC; ++i) {
      const int key = kb + (NT / 16) * i;
      *reinterpret_cast<uint4*>(&Ks[b][key][pb * 8]) = kr[i];
      const unsigned wv[4] = {vr[i].x, vr[i].y, vr[i].z, vr[i].w};
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        Vt[b][fr_vt_idx(pb * 8 + 2 * u, key)] = (_Float16)fr_bf((unsigned short)(wv[u] & 0xFFFFu));
        Vt[b][fr_vt_idx(pb * 8 + 2 * u + 1, key)] = (_Float16)fr_bf((unsigned short)(wv[u] >> 16));
      }
    }
  };
  // V^T read bases: row d = 16 dt + l16 (dt a constant 512-element step), chunk (2 s + hh) ^ x
  const int vx = (l16 >> 2) & 3;
  const int vb0 = l16 * FR_VT_LD + (((0 + hh) ^ vx) << 3);
  const int vb1 = l16 * FR_VT_LD + (((2 + hh) ^ vx) << 3);
  load(jbeg);
  int buf = 0;
  for (int j0 = jbeg; j0 <= pos_last; j0 += FR_KT) {
    if (!DB) fr_lds_barrier();
    store(buf);
    fr_lds_barrier();
    if (j0 + FR_KT <= pos_last) load(j0 + FR_KT);
    const int cb = buf;
    if (DB) buf ^= 1;
    if (!wlive || j0 > pw15 || j0 + FR_KT - 1 < lw0) continue;
    f32x8 sc[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const bf16x8 kf =
            *reinterpret_cast<const bf16x8*>(&Ks[cb][16 * s + l16][16 * ks + 8 * hh]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kf, qf[ks], acc);
      }
      sc[s] = acc;
    }
    const int dbase = pw0 - j0 - (FR_KT - 1);
    const bool bias = dbase < extent;
    if (bias) {
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        const int dist = dbase + 16 * g + l16;
        unsigned short pv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e)
          pv[e] = (dist >= 0 && dist < extent) ? P[(long)(8 * hh + e) * extent + dist] : 0;
        const bf16x8 pf = __builtin_bit_cast(bf16x8, pv);
        f32x8 gacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        gacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf, rhi, gacc);
        gacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf, rlo, gacc);
        float4* gp = reinterpret_cast<float4*>(&Gs[w][l16][16 * g + 8 * hh]);
        gp[0] = float4{gacc[0], gacc[1], gacc[2], gacc[3]};
        gp[1] = float4{gacc[4], gacc[5], gacc[6], gacc[7]};
      }
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
      __builtin_amdgcn_wave_barrier();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }
    // interior: every lane sees all 32 keys (wave-uniform ballot)
    const bool seen = (j0 + FR_KT - 1 <= prow) && (j0 >= plo);
    const bool interior = __builtin_amdgcn_ballot_w32(!seen) == 0u;
    const float* gr = &Gs[w][l16][l16 - 8 * hh + 8];
    float mx = -INFINITY;
    if (interior) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float v = sc[s][e] * scale;
          if (bias) v = v + gr[23 - 16 * s - e];
          v = v * LOG2E;
          sc[s][e] = v;
          mx = fmaxf(mx, v);
        }
      }
    } else {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int kj = j0 + 16 * s + 8 * hh + e;
          float v = sc[s][e] * scale;
          if (bias) v = v + gr[23 - 16 * s - e];
          v = (kj <= prow && kj >= plo) ? v * LOG2E : -INFINITY;
          sc[s][e] = v;
          mx = fmaxf(mx, v);
        }
      }
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    const float mn = fmaxf(m, mx);
    const float mu = (mn == -INFINITY) ? 0.f : mn;
    const float corr = exp2f(m - mu);
    float rs = 0.f;
    f16x8 pf[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float p = __builtin_amdgcn_exp2f(sc[s][e] - mu);
        rs += p;
        pf[s][e] = (_Float16)p;
      }
    }
    rs += __shfl_xor(rs, 16, 32);
    l = l * corr + rs;
    m = mn;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) oacc[dt] *= corr;
    const _Float16* vt = Vt[cb];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const _Float16* vs = vt + (s ? vb1 : vb0);
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const f16x8 vf = *reinterpret_cast<const f16x8*>(vs + dt * 16 * FR_VT_LD);
        oacc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf[s], oacc[dt]);
      }
    }
  }
  const int row = tw0 + l16;
  if (!wlive || row > tl) return;
  const float sk = sink[(long)row * ld_sink + h] * LOG2E;
  const float mf = fmaxf(m, sk);
  const float c = exp2f(m - mf);
  const float lf = l * c + exp2f(sk - mf);
  const float f = c / lf;
  float* op = o + (long)row * ld_o + h * FR_HD + 8 * hh;
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    float4* p4 = reinterpret_cast<float4*>(op + 16 * dt);
    p4[0] = float4{oacc[dt][0] * f, oacc[dt][1] * f, oacc[dt][2] * f, oacc[dt][3] * f};
    p4[1] = float4{oacc[dt][4] * f, oacc[dt][5] * f, oacc[dt][6] * f, oacc[dt][7] * f};
  }
}

#define FAR_KERNEL(NAME, DB)                                                                       \
  extern "C" __global__ __launch_bounds__(256) void NAME(                                          \
      const unsigned short* __restrict__ q, int ld_q, const unsigned short* __restrict__ k_pool,   \
      const unsigned short* __restrict__ v_pool, const int* __restrict__ table, int table_ld,      \
      const int* __restrict__ row_seq, const int* __restrict__ row_pos, const float* __restrict__ rp, \
      int ld_rp, const unsigned short* __restrict__ P, const float* __restrict__ sink, int ld_sink, \
      float* __restrict__ o, int ld_o, int T, int H, int KV, int extent, int window) {             \
    far_body<DB>(q, ld_q, k_pool, v_pool, table, table_ld, row_seq, row_pos, rp, ld_rp, P, sink,   \
                 ld_sink, o, ld_o, T, H, KV, extent, window);                                      \
  }
FAR_KERNEL(ink_far_wm128, false)
FAR_KERNEL(ink_far_db128, true)
