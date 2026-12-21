// Saber gated-delta-net kernels, CLEANROOM-2 (CR2-3c): the WY chunk scan of the prefill (spec 2.8), one body
// with three compile-time gate policies:
//   kGateSplit  -- the certified form: gates split about the chunk midpoint and clamped at 80 nats;
//   kGateExact  -- exact gates, the state operand weighted as each fragment is read ("xg0");
//   kGateExactW -- exact gates, the weighted state operand written once into LDS ("xg" / "xg2").
//
// Workgroup = (v half, v head, sequence), eight waves; the state of the 64-wide v half is held in registers
// transposed (C[m = k][n = v]), four 16x16 tiles a wave. Per 64-token chunk: U = K S^T, O = S Q^T and P = K Q^T
// (bf16 WMMA chains over the eight k tiles), W = beta (V - e^g U), the causal sA, V' = A W, O continued by
// V' sA^T, then S = e^(..) (S + K^T V'). Every chain is issued in the order the spec gives, operands in the
// spec's fragment convention; every bf16 pack is away16 except the exact forms' state operand (rne16).
#pragma once
#include "sgdn_prims.h"

namespace sgdn {

enum ScanGate { kGateSplit = 0, kGateExact = 1, kGateExactW = 2 };

constexpr int kScanKP = 132;   // LDS pitch of the [64][128] k and state tiles (bf16)
constexpr int kScanCP = 68;    // LDS pitch of the [64][64] chunk tiles (bf16)

struct ScanLds {
  u16 k[kChunk][kScanKP];   // the chunk's K, [token][k]
  u16 a[kChunk][kScanCP];   // the causal sA, [i][j]
  u16 s[kChunk][kScanKP];   // the state, [v][k]
  u16 w[kChunk][kScanCP];   // W, [v][token]; the exact-W form's weighted V' after use
  u16 d[kChunk][kScanCP];   // V as [token][v], then V' as [v][token]
  float ge[kChunk], gv[kChunk], rs[kChunk], bt[kChunk];
};
static_assert(sizeof(ScanLds) == 60928, "the scan's LDS budget");

template <int KIND, int GATE, bool IDX = false>
__device__ __forceinline__ void chunk_scan(const u16* __restrict__ q, const u16* __restrict__ k,
                                           const u16* __restrict__ v, const u16* __restrict__ a_mat,
                                           const float* __restrict__ gcs, const float* __restrict__ beta,
                                           const void* __restrict__ h0v, u16* __restrict__ o, void* __restrict__ htv,
                                           const int* __restrict__ cu, int H, int Hg, float scale,
                                           const int* __restrict__ h0_idx = nullptr,
                                           const int* __restrict__ ht_idx = nullptr) {
  typedef typename StateElem<KIND>::type ST;
  __shared__ __attribute__((aligned(16))) ScanLds L;
  const int bv = blockIdx.x, hv = blockIdx.y, nq = blockIdx.z;
  const int v0 = 64 * bv;
  const int hq = hv / (H / Hg);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int c = lane & 15, h = lane >> 4;
  const int mt = wave >> 1;            // token tile (U, O, W, sA, V')
  const int ntb = 2 * (wave & 1);      // first of the wave's two v tiles
  const int kt0 = 2 * (wave >> 1);     // state tiles: k tiles kt0, kt0+1 x v tiles vt0, vt0+1
  const int vt0 = 2 * (wave & 1);
  const int tb = cu[nq], te = cu[nq + 1];

  // ---- prologue: the state from h0, transposed into registers, and its bf16 copy in LDS
  const long s0 = IDX ? (long)h0_idx[nq] : (long)nq;
  const ST* h0 = (const ST*)h0v + (s0 * H + hv) * kDim * kDim;
  f32x8 St[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int KT = kt0 + t / 2, VT = vt0 + t % 2;
    float tmp[8];
    state_load<KIND, 8>(tmp, h0 + (long)(v0 + 16 * VT + c) * kDim + 16 * KT + 8 * h);
#pragma unroll
    for (int e = 0; e < 8; ++e) St[t][e] = tmp[e];
    u16* sp = &L.s[16 * VT + c][16 * KT + 8 * h];
    *(u32x2*)sp = u32x2{away16x2(St[t][0], St[t][1]), away16x2(St[t][2], St[t][3])};
    *(u32x2*)(sp + 4) = u32x2{away16x2(St[t][4], St[t][5]), away16x2(St[t][6], St[t][7])};
  }

  // ---- staging of the chunk's K (4 x 16 B a thread) and V (2 x 16 B), issued one chunk ahead
  const long kpitch = (long)Hg * kDim, vpitch = (long)H * kDim;
  const u16* kbase = k + (long)hq * kDim;
  const u16* vbase = v + (long)hv * kDim + v0;
  u32x4 pk[4], pv[2];
  float pg = 0.0f, pb = 0.0f, pg0 = 0.0f, pgl = 0.0f;   // the chunk's gates (thread t < 64: token t), first, last
  auto stage_load = [&](int cs) {
    const int lim = min(kChunk, te - cs) - 1;
    pg0 = gcs[(long)cs * H + hv];
    pgl = gcs[(long)(cs + lim) * H + hv];
    if (tid <= lim) {
      pg = gcs[(long)(cs + tid) * H + hv];
      pb = beta[(long)(cs + tid) * H + hv];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int s = tid + 256 * i, r = min(s >> 4, lim), sg = s & 15;
      pk[i] = *(const u32x4*)(kbase + (long)(cs + r) * kpitch + 8 * sg);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int s = tid + 256 * i, r = min(s >> 3, lim), sg = s & 7;
      pv[i] = *(const u32x4*)(vbase + (long)(cs + r) * vpitch + 8 * sg);
    }
  };
  if (tb < te) stage_load(tb);
  lds_sync();

  for (int c0 = tb; c0 < te; c0 += kChunk) {
    const int nval = min(kChunk, te - c0), lim = nval - 1;
    // ---- step 1: gates and the staged chunk into LDS
    const float gl = pgl;
    const float cref = 0.5f * (pg0 + gl);
    const bool gok = tid < nval;
    const float ggr = gok ? pg : 0.0f;
    const float btr = gok ? pb : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int s = tid + 256 * i, r = s >> 4, sg = s & 15;
      u16* dst = &L.k[r][8 * sg];
      *(u32x2*)dst = u32x2{pk[i].x, pk[i].y};
      *(u32x2*)(dst + 4) = u32x2{pk[i].z, pk[i].w};
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int s = tid + 256 * i, r = s >> 3, sg = s & 7;
      u16* dst = &L.d[r][8 * sg];
      *(u32x2*)dst = u32x2{pv[i].x, pv[i].y};
      *(u32x2*)(dst + 4) = u32x2{pv[i].z, pv[i].w};
    }
#ifndef SGDN_SCAN_OPT_FIFO
    if (c0 + kChunk < te) stage_load(c0 + kChunk);
#endif
    if (tid < kChunk) {
      const bool ok = gok;
      L.bt[tid] = btr;
      L.ge[tid] = E(ggr);
      if constexpr (GATE == kGateSplit) {
        L.gv[tid] = ok ? E(fminf(cref - ggr, 80.0f)) : 0.0f;
        L.rs[tid] = ok ? scale * E(fminf(ggr - cref, 80.0f)) : 0.0f;
      } else {
        L.gv[tid] = ok ? E(gl - ggr) : 0.0f;
        L.rs[tid] = ggr;
      }
    }
    lds_sync();   // (1)

    // ---- step 2: the three chains over the k tiles
    const int qi = min(16 * mt + c, lim);
    const u16* qrow = q + ((long)(c0 + qi) * Hg + hq) * kDim;
    f32x8 U[2], O[2], P[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) { U[i] = zero8(); O[i] = zero8(); P[i] = zero8(); }
#pragma unroll
    for (int sk = 0; sk < 8; ++sk) {
      const bf16x8 fq = frag_row(qrow + 16 * sk, h);
      const bf16x8 fk = frag_row(&L.k[16 * mt + c][16 * sk], h);
      const bf16x8 fs0 = frag_row(&L.s[16 * ntb + c][16 * sk], h);
      const bf16x8 fs1 = frag_row(&L.s[16 * (ntb + 1) + c][16 * sk], h);
      const bf16x8 fk0 = frag_row(&L.k[16 * ntb + c][16 * sk], h);
      const bf16x8 fk1 = frag_row(&L.k[16 * (ntb + 1) + c][16 * sk], h);
      U[0] = wmma(fk, fs0, U[0]);
      U[1] = wmma(fk, fs1, U[1]);
      O[0] = wmma(fs0, fq, O[0]);
      O[1] = wmma(fs1, fq, O[1]);
      P[0] = wmma(fk0, fq, P[0]);
      P[1] = wmma(fk1, fq, P[1]);
      // issue order (the scheduler's groups): per two k steps the four q loads, the ten LDS fragment loads, then
      // the twelve WMMAs, so independent chains interleave while the next step's operands are in flight
      if (sk & 1) {
        __builtin_amdgcn_sched_group_barrier(0x020, 4, 0);    // VMEM reads
        __builtin_amdgcn_sched_group_barrier(0x100, 10, 0);   // DS reads
        __builtin_amdgcn_sched_group_barrier(0x008, 12, 0);   // WMMA
      }
    }
#ifdef SGDN_SCAN_OPT_FIFO
    // Issue next-chunk stage_load AFTER step 2's qrow loads so FIFO loadcnt retires qrow first.
    if (c0 + kChunk < te) stage_load(c0 + kChunk);
#endif

    // the V' chain's A fragments (global), issued before the VALU work of steps 3-5 so it covers their latency
    bf16x8 fa6[4];
    {
      const int ai = min(16 * mt + c, lim);
      const u16* arow = a_mat + ((long)(c0 + ai) * H + hv) * kChunk;
#pragma unroll
      for (int sk = 0; sk < 4; ++sk) fa6[sk] = frag_row(arow + 16 * sk, h);
    }

    // ---- steps 3-5: O scaled, W, sA
    const float og = scale * L.ge[16 * mt + c];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int e = 0; e < 8; ++e) O[i][e] = O[i][e] * og;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int vv = 16 * (ntb + i) + c;
      float wv[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = 16 * mt + 8 * h + e;
        wv[e] = L.bt[t] * (bf(L.d[t][vv]) - L.ge[t] * U[i][e]);
      }
      u16* wp = &L.w[vv][16 * mt + 8 * h];
      *(u32x2*)wp = u32x2{away16x2(wv[0], wv[1]), away16x2(wv[2], wv[3])};
      *(u32x2*)(wp + 4) = u32x2{away16x2(wv[4], wv[5]), away16x2(wv[6], wv[7])};
    }
    {
      const int ii = 16 * mt + c;
      float av[2][8];
      if constexpr (GATE == kGateSplit) {
        const float ri = L.rs[ii];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int j = 16 * (ntb + i) + 8 * h + e;
            av[i][e] = (j <= ii) ? P[i][e] * ri : 0.0f;
          }
      } else {
        const float ri = L.rs[ii];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int j = 16 * (ntb + i) + 8 * h + e;
            av[i][e] = (j <= ii) ? P[i][e] * (scale * E(fminf(ri - L.rs[j], 0.0f))) : 0.0f;
          }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        u16* ap = &L.a[ii][16 * (ntb + i) + 8 * h];
        *(u32x2*)ap = u32x2{away16x2(av[i][0], av[i][1]), away16x2(av[i][2], av[i][3])};
        *(u32x2*)(ap + 4) = u32x2{away16x2(av[i][4], av[i][5]), away16x2(av[i][6], av[i][7])};
      }
    }
    lds_sync();   // (2)

    // ---- step 6: V' = A W (A from global), weighted (split form) or not (exact forms), into D as [v][token]
    {
      f32x8 Vp[2] = {zero8(), zero8()};
#pragma unroll
      for (int sk = 0; sk < 4; ++sk) {
#pragma unroll
        for (int i = 0; i < 2; ++i) Vp[i] = wmma(fa6[sk], frag_row(&L.w[16 * (ntb + i) + c][16 * sk], h), Vp[i]);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float dv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          if constexpr (GATE == kGateSplit) dv[e] = Vp[i][e] * L.gv[16 * mt + 8 * h + e];
          else dv[e] = Vp[i][e];
        }
        u16* dp = &L.d[16 * (ntb + i) + c][16 * mt + 8 * h];
        *(u32x2*)dp = u32x2{away16x2(dv[0], dv[1]), away16x2(dv[2], dv[3])};
        *(u32x2*)(dp + 4) = u32x2{away16x2(dv[4], dv[5]), away16x2(dv[6], dv[7])};
      }
    }
    lds_sync();   // (3)

    // ---- step 7: O continued by V' sA^T, stored
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
      const bf16x8 fa = frag_row(&L.a[16 * mt + c][16 * sk], h);
#pragma unroll
      for (int i = 0; i < 2; ++i) O[i] = wmma(frag_row(&L.d[16 * (ntb + i) + c][16 * sk], h), fa, O[i]);
    }
    {
      const int ti = 16 * mt + c;
      if (ti < nval) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          u16* op = o + ((long)(c0 + ti) * H + hv) * kDim + v0 + 16 * (ntb + i) + 8 * h;
          *(u32x4*)op = u32x4{away16x2(O[i][0], O[i][1]), away16x2(O[i][2], O[i][3]),
                              away16x2(O[i][4], O[i][5]), away16x2(O[i][6], O[i][7])};
        }
      }
    }

    // ---- step 8: the state
    if constexpr (GATE == kGateExactW) {
      // each lane's own 16 V' elements, weighted, into W at V''s [v][token] layout
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int vv = 16 * (ntb + i) + c;
        const u16* dp = &L.d[vv][16 * mt + 8 * h];
        const u32x2 r0 = *(const u32x2*)dp, r1 = *(const u32x2*)(dp + 4);
        const u32 raw[4] = {r0.x, r0.y, r1.x, r1.y};
        u32 wv[4];
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) {
          const int t = 16 * mt + 8 * h + 2 * e2;
          const u32 lo = rne16(bf_lo(raw[e2]) * L.gv[t]);
          const u32 hi = rne16(bf_hi(raw[e2]) * L.gv[t + 1]);
          wv[e2] = lo | (hi << 16);
        }
        u16* wp = &L.w[vv][16 * mt + 8 * h];
        *(u32x2*)wp = u32x2{wv[0], wv[1]};
        *(u32x2*)(wp + 4) = u32x2{wv[2], wv[3]};
      }
      lds_sync();
    }
    {
      float ec, lam;
      if constexpr (GATE == kGateSplit) { ec = E(cref); lam = E(gl - cref); }
      else { ec = E(gl); lam = 1.0f; }
#pragma unroll
      for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) St[t][e] = St[t][e] * ec;
#pragma unroll
      for (int sk = 0; sk < 4; ++sk) {
        bf16x8 fv[2];
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) {
          const int vv = 16 * (vt0 + vt) + c;
          if constexpr (GATE == kGateSplit) {
            fv[vt] = frag_row(&L.d[vv][16 * sk], h);
          } else if constexpr (GATE == kGateExactW) {
            fv[vt] = frag_row(&L.w[vv][16 * sk], h);
          } else {
            const bf16x8 raw = frag_row(&L.d[vv][16 * sk], h);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const int t = 16 * sk + 8 * (e >> 2) + 4 * h + (e & 3);
              fv[vt][e] = (short)rne16(bf((u16)raw[e]) * L.gv[t]);
            }
          }
        }
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          const bf16x8 fk = frag_col(&L.k[16 * sk][16 * (kt0 + kt) + c], kScanKP, h);
#pragma unroll
          for (int vt = 0; vt < 2; ++vt) St[2 * kt + vt] = wmma(fk, fv[vt], St[2 * kt + vt]);
        }
      }
      if constexpr (GATE == kGateSplit) {
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
          for (int e = 0; e < 8; ++e) St[t][e] = St[t][e] * lam;
      }
      (void)lam;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int KT = kt0 + t / 2, VT = vt0 + t % 2;
        u16* sp = &L.s[16 * VT + c][16 * KT + 8 * h];
        *(u32x2*)sp = u32x2{away16x2(St[t][0], St[t][1]), away16x2(St[t][2], St[t][3])};
        *(u32x2*)(sp + 4) = u32x2{away16x2(St[t][4], St[t][5]), away16x2(St[t][6], St[t][7])};
      }
    }
    lds_sync();   // (4)
  }

  // ---- the final state
  const long st_s = IDX ? (long)ht_idx[nq] : (long)nq;
  ST* ht = (ST*)htv + (st_s * H + hv) * kDim * kDim;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int KT = kt0 + t / 2, VT = vt0 + t % 2;
    float tmp[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) tmp[e] = St[t][e];
    state_store<KIND, 8>(ht + (long)(v0 + 16 * VT + c) * kDim + 16 * KT + 8 * h, tmp);
  }
}

// QW4-W2: 32-wide V-quarter twin (`gridDim.x = 4`, 64 WGs at H=16 on 64-CU gfx1201 = 100% CU utilization).
// FP16 keeps the original WMMA chains. In FP32 mode each state operand
// contributes a high BF16 term and a rounded BF16 residual to both products.
constexpr int kScanVP32 = 36;
struct ScanLds32 {
  u16 k[kChunk][kScanKP];
  u16 a[kChunk][kScanCP];
  u16 s[32][kScanKP];
  u16 w[32][kScanCP];
  union {
    u16 dv[kChunk][kScanVP32];
    u16 dp[32][kScanCP];
  } d;
  float ge[kChunk], gv[kChunk], rs[kChunk], bt[kChunk];
};

template <int KIND, int GATE, bool IDX = false>
__device__ __forceinline__ void chunk_scan_v32(const u16* __restrict__ q, const u16* __restrict__ k,
                                               const u16* __restrict__ v, const u16* __restrict__ a_mat,
                                               const float* __restrict__ gcs, const float* __restrict__ beta,
                                               const void* __restrict__ h0v, u16* __restrict__ o, void* __restrict__ htv,
                                               const int* __restrict__ cu, int H, int Hg, float scale,
                                               const int* __restrict__ h0_idx = nullptr,
                                               const int* __restrict__ ht_idx = nullptr) {
  typedef typename StateElem<KIND>::type ST;
  __shared__ __attribute__((aligned(16))) ScanLds32 L;
  __shared__ __attribute__((aligned(16))) u16 residual[KIND == kStateF32 ? 32 : 1][kScanKP];
  auto stage_state = [&](int vrow, int col, f32x8 values) {
    u16* sp = &L.s[vrow][col];
    if constexpr (KIND == kStateF32) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const u16 hi = rne16(values[j]);
        sp[j] = hi;
        residual[vrow][col + j] = rne16(values[j] - bf(hi));
      }
    } else {
      *(u32x2*)sp = u32x2{away16x2(values[0], values[1]), away16x2(values[2], values[3])};
      *(u32x2*)(sp + 4) = u32x2{away16x2(values[4], values[5]), away16x2(values[6], values[7])};
    }
  };
  const int bv = blockIdx.x, hv = blockIdx.y, nq = blockIdx.z;
  const int v0 = 32 * bv;
  const int hq = hv / (H / Hg);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int c = lane & 15, h = lane >> 4;
  const int mt = wave >> 1;            // token tile 0..3
  const int vt = wave & 1;             // this wave's single v tile 0..1 (inside the 32-wide V quarter)
  const int ptb = 2 * vt;              // P / sA j-tile pair 0,1 or 2,3
  const int kt0 = 2 * (wave >> 1);     // state tiles: k tiles kt0, kt0+1 x v tile vt
  const int tb = cu[nq], te = cu[nq + 1];

  const long s0 = IDX ? (long)h0_idx[nq] : (long)nq;
  const ST* h0 = (const ST*)h0v + (s0 * H + hv) * kDim * kDim;
  f32x8 St[2];
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    const int KT = kt0 + kt;
    float tmp[8];
    state_load<KIND, 8>(tmp, h0 + (long)(v0 + 16 * vt + c) * kDim + 16 * KT + 8 * h);
#pragma unroll
    for (int e = 0; e < 8; ++e) St[kt][e] = tmp[e];
    stage_state(16 * vt + c, 16 * KT + 8 * h, St[kt]);
  }

  const long kpitch = (long)Hg * kDim, vpitch = (long)H * kDim;
  const u16* kbase = k + (long)hq * kDim;
  const u16* vbase = v + (long)hv * kDim + v0;
  u32x4 pk[4], pv;
  float pg = 0.0f, pb = 0.0f, pg0 = 0.0f, pgl = 0.0f;
  auto stage_load = [&](int cs) {
    const int lim = min(kChunk, te - cs) - 1;
    pg0 = gcs[(long)cs * H + hv];
    pgl = gcs[(long)(cs + lim) * H + hv];
    if (tid <= lim) {
      pg = gcs[(long)(cs + tid) * H + hv];
      pb = beta[(long)(cs + tid) * H + hv];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int s = tid + 256 * i, r = min(s >> 4, lim), sg = s & 15;
      pk[i] = *(const u32x4*)(kbase + (long)(cs + r) * kpitch + 8 * sg);
    }
    {
      const int r = min(tid >> 2, lim), sg = tid & 3;
      pv = *(const u32x4*)(vbase + (long)(cs + r) * vpitch + 8 * sg);
    }
  };
  if (tb < te) stage_load(tb);
  lds_sync();

  for (int c0 = tb; c0 < te; c0 += kChunk) {
    const int nval = min(kChunk, te - c0), lim = nval - 1;
    const float gl = pgl;
    const float cref = 0.5f * (pg0 + gl);
    const bool gok = tid < nval;
    const float ggr = gok ? pg : 0.0f;
    const float btr = gok ? pb : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int s = tid + 256 * i, r = s >> 4, sg = s & 15;
      u16* dst = &L.k[r][8 * sg];
      *(u32x2*)dst = u32x2{pk[i].x, pk[i].y};
      *(u32x2*)(dst + 4) = u32x2{pk[i].z, pk[i].w};
    }
    {
      const int r = tid >> 2, sg = tid & 3;
      u16* dst = &L.d.dv[r][8 * sg];
      *(u32x2*)dst = u32x2{pv.x, pv.y};
      *(u32x2*)(dst + 4) = u32x2{pv.z, pv.w};
    }
    // QW4-W8b: issue this chunk's Q prologue (2-step ring) alongside next-chunk K/V staging,
    // and add WMMA/DS/VMEM sched_group_barrier hints (100% bit-exact, 1.11x faster on 8k).
    const int qi = min(16 * mt + c, lim);
    const u16* qrow = q + ((long)(c0 + qi) * Hg + hq) * kDim;
    bf16x8 fq0 = frag_row(qrow, h);
    bf16x8 fq1 = frag_row(qrow + 16, h);
    if (c0 + kChunk < te) stage_load(c0 + kChunk);
    if (tid < kChunk) {
      const bool ok = gok;
      L.bt[tid] = btr;
      L.ge[tid] = E(ggr);
      if constexpr (GATE == kGateSplit) {
        L.gv[tid] = ok ? E(fminf(cref - ggr, 80.0f)) : 0.0f;
        L.rs[tid] = ok ? scale * E(fminf(ggr - cref, 80.0f)) : 0.0f;
      } else {
        L.gv[tid] = ok ? E(gl - ggr) : 0.0f;
        L.rs[tid] = ggr;
      }
    }
    lds_sync();

    f32x8 U = zero8(), O = zero8(), P[2] = {zero8(), zero8()};
#pragma unroll
    for (int sk = 0; sk < 8; ++sk) {
      const bf16x8 fq = (sk & 1) ? fq1 : fq0;
      if (sk + 2 < 8) {
        const bf16x8 fqn = frag_row(qrow + 16 * (sk + 2), h);
        if (sk & 1) fq1 = fqn; else fq0 = fqn;
      }
      const bf16x8 fk = frag_row(&L.k[16 * mt + c][16 * sk], h);
      const bf16x8 fs = frag_row(&L.s[16 * vt + c][16 * sk], h);
      const bf16x8 fk0 = frag_row(&L.k[16 * ptb + c][16 * sk], h);
      const bf16x8 fk1 = frag_row(&L.k[16 * (ptb + 1) + c][16 * sk], h);
      U = wmma(fk, fs, U);
      O = wmma(fs, fq, O);
      if constexpr (KIND == kStateF32) {
        const bf16x8 lo = frag_row(&residual[16 * vt + c][16 * sk], h);
        U = wmma(fk, lo, U);
        O = wmma(lo, fq, O);
      }
      P[0] = wmma(fk0, fq, P[0]);
      P[1] = wmma(fk1, fq, P[1]);
      if (sk & 1) {
        __builtin_amdgcn_sched_group_barrier(0x020, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);
      }
    }

    bf16x8 fa6[4];
    {
      const int ai = min(16 * mt + c, lim);
      const u16* arow = a_mat + ((long)(c0 + ai) * H + hv) * kChunk;
#pragma unroll
      for (int sk = 0; sk < 4; ++sk) fa6[sk] = frag_row(arow + 16 * sk, h);
    }

    const float og = scale * L.ge[16 * mt + c];
#pragma unroll
    for (int e = 0; e < 8; ++e) O[e] = O[e] * og;
    {
      const int vv = 16 * vt + c;
      float wv[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = 16 * mt + 8 * h + e;
        wv[e] = L.bt[t] * (bf(L.d.dv[t][vv]) - L.ge[t] * U[e]);
      }
      u16* wp = &L.w[vv][16 * mt + 8 * h];
      *(u32x2*)wp = u32x2{away16x2(wv[0], wv[1]), away16x2(wv[2], wv[3])};
      *(u32x2*)(wp + 4) = u32x2{away16x2(wv[4], wv[5]), away16x2(wv[6], wv[7])};
    }
    {
      const int ii = 16 * mt + c;
      float av[2][8];
      if constexpr (GATE == kGateSplit) {
        const float ri = L.rs[ii];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int j = 16 * (ptb + i) + 8 * h + e;
            av[i][e] = (j <= ii) ? P[i][e] * ri : 0.0f;
          }
      } else {
        const float ri = L.rs[ii];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int j = 16 * (ptb + i) + 8 * h + e;
            av[i][e] = (j <= ii) ? P[i][e] * (scale * E(fminf(ri - L.rs[j], 0.0f))) : 0.0f;
          }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        u16* ap = &L.a[ii][16 * (ptb + i) + 8 * h];
        *(u32x2*)ap = u32x2{away16x2(av[i][0], av[i][1]), away16x2(av[i][2], av[i][3])};
        *(u32x2*)(ap + 4) = u32x2{away16x2(av[i][4], av[i][5]), away16x2(av[i][6], av[i][7])};
      }
    }
    lds_sync();

    {
      f32x8 Vp = zero8();
#pragma unroll
      for (int sk = 0; sk < 4; ++sk)
        Vp = wmma(fa6[sk], frag_row(&L.w[16 * vt + c][16 * sk], h), Vp);
      float dv[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        if constexpr (GATE == kGateSplit) dv[e] = Vp[e] * L.gv[16 * mt + 8 * h + e];
        else dv[e] = Vp[e];
      }
      u16* dp = &L.d.dp[16 * vt + c][16 * mt + 8 * h];
      *(u32x2*)dp = u32x2{away16x2(dv[0], dv[1]), away16x2(dv[2], dv[3])};
      *(u32x2*)(dp + 4) = u32x2{away16x2(dv[4], dv[5]), away16x2(dv[6], dv[7])};
    }
    lds_sync();

#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
      const bf16x8 fa = frag_row(&L.a[16 * mt + c][16 * sk], h);
      O = wmma(frag_row(&L.d.dp[16 * vt + c][16 * sk], h), fa, O);
    }
    {
      const int ti = 16 * mt + c;
      if (ti < nval) {
        u16* op = o + ((long)(c0 + ti) * H + hv) * kDim + v0 + 16 * vt + 8 * h;
        *(u32x4*)op = u32x4{away16x2(O[0], O[1]), away16x2(O[2], O[3]),
                            away16x2(O[4], O[5]), away16x2(O[6], O[7])};
      }
    }

    if constexpr (GATE == kGateExactW) {
      const int vv = 16 * vt + c;
      const u16* dp = &L.d.dp[vv][16 * mt + 8 * h];
      const u32x2 r0 = *(const u32x2*)dp, r1 = *(const u32x2*)(dp + 4);
      const u32 raw[4] = {r0.x, r0.y, r1.x, r1.y};
      u32 wv[4];
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2) {
        const int t = 16 * mt + 8 * h + 2 * e2;
        const u32 lo = rne16(bf_lo(raw[e2]) * L.gv[t]);
        const u32 hi = rne16(bf_hi(raw[e2]) * L.gv[t + 1]);
        wv[e2] = lo | (hi << 16);
      }
      u16* wp = &L.w[vv][16 * mt + 8 * h];
      *(u32x2*)wp = u32x2{wv[0], wv[1]};
      *(u32x2*)(wp + 4) = u32x2{wv[2], wv[3]};
      lds_sync();
    }
    {
      float ec, lam;
      if constexpr (GATE == kGateSplit) { ec = E(cref); lam = E(gl - cref); }
      else { ec = E(gl); lam = 1.0f; }
#pragma unroll
      for (int kt = 0; kt < 2; ++kt)
#pragma unroll
        for (int e = 0; e < 8; ++e) St[kt][e] = St[kt][e] * ec;
#pragma unroll
      for (int sk = 0; sk < 4; ++sk) {
        const int vv = 16 * vt + c;
        bf16x8 fv;
        if constexpr (GATE == kGateSplit) {
          fv = frag_row(&L.d.dp[vv][16 * sk], h);
        } else if constexpr (GATE == kGateExactW) {
          fv = frag_row(&L.w[vv][16 * sk], h);
        } else {
          const bf16x8 raw = frag_row(&L.d.dp[vv][16 * sk], h);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int t = 16 * sk + 8 * (e >> 2) + 4 * h + (e & 3);
            fv[e] = (short)rne16(bf((u16)raw[e]) * L.gv[t]);
          }
        }
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          const bf16x8 fk = frag_col(&L.k[16 * sk][16 * (kt0 + kt) + c], kScanKP, h);
          St[kt] = wmma(fk, fv, St[kt]);
        }
      }
      if constexpr (GATE == kGateSplit) {
#pragma unroll
        for (int kt = 0; kt < 2; ++kt)
#pragma unroll
          for (int e = 0; e < 8; ++e) St[kt][e] = St[kt][e] * lam;
      }
      (void)lam;
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int KT = kt0 + kt;
        stage_state(16 * vt + c, 16 * KT + 8 * h, St[kt]);
      }
    }
    lds_sync();
  }

  const long st_s = IDX ? (long)ht_idx[nq] : (long)nq;
  ST* ht = (ST*)htv + (st_s * H + hv) * kDim * kDim;
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    const int KT = kt0 + kt;
    float tmp[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) tmp[e] = St[kt][e];
    state_store<KIND, 8>(ht + (long)(v0 + 16 * vt + c) * kDim + 16 * KT + 8 * h, tmp);
  }
}

}  // namespace sgdn

// One scan symbol: the parameter list is the kernarg ABI (names, order, sizes), shared by every object.
#define SGDN_SCAN_KERNEL(NAME, KIND, GATE)                                                                     \
  extern "C" __global__ __launch_bounds__(256) void NAME(                                                     \
      sgdn::cbf q, sgdn::cbf k, sgdn::cbf v, sgdn::cbf a_mat, sgdn::cf32 gcs, sgdn::cf32 beta, sgdn::cany h0,  \
      sgdn::wbf o, sgdn::wany ht, sgdn::ci32 cu, int h, int hg, float scale) {                                \
    sgdn::chunk_scan<KIND, GATE>(q, k, v, a_mat, gcs, beta, h0, o, ht, cu, h, hg, scale);                      \
  }

#define SGDN_SCAN_V32_KERNEL(NAME, KIND, GATE)                                                                 \
  extern "C" __global__ __launch_bounds__(256) void NAME(                                                     \
      sgdn::cbf q, sgdn::cbf k, sgdn::cbf v, sgdn::cbf a_mat, sgdn::cf32 gcs, sgdn::cf32 beta, sgdn::cany h0,  \
      sgdn::wbf o, sgdn::wany ht, sgdn::ci32 cu, int h, int hg, float scale) {                                \
    sgdn::chunk_scan_v32<KIND, GATE>(q, k, v, a_mat, gcs, beta, h0, o, ht, cu, h, hg, scale);                  \
  }

#define SGDN_SCAN_IDX_KERNEL(NAME, KIND, GATE)                                                                 \
  extern "C" __global__ __launch_bounds__(256) void NAME(                                                     \
      sgdn::cbf q, sgdn::cbf k, sgdn::cbf v, sgdn::cbf a_mat, sgdn::cf32 gcs, sgdn::cf32 beta, sgdn::cany h0,  \
      sgdn::wbf o, sgdn::wany ht, sgdn::ci32 cu, int h, int hg, float scale, sgdn::ci32 h0_idx,                \
      sgdn::ci32 ht_idx) {                                                                                     \
    sgdn::chunk_scan<KIND, GATE, true>(q, k, v, a_mat, gcs, beta, h0, o, ht, cu, h, hg, scale, h0_idx,         \
                                       ht_idx);                                                                \
  }

#define SGDN_SCAN_V32_IDX_KERNEL(NAME, KIND, GATE)                                                             \
  extern "C" __global__ __launch_bounds__(256) void NAME(                                                     \
      sgdn::cbf q, sgdn::cbf k, sgdn::cbf v, sgdn::cbf a_mat, sgdn::cf32 gcs, sgdn::cf32 beta, sgdn::cany h0,  \
      sgdn::wbf o, sgdn::wany ht, sgdn::ci32 cu, int h, int hg, float scale, sgdn::ci32 h0_idx,                \
      sgdn::ci32 ht_idx) {                                                                                     \
    sgdn::chunk_scan_v32<KIND, GATE, true>(q, k, v, a_mat, gcs, beta, h0, o, ht, cu, h, hg, scale, h0_idx,     \
                                           ht_idx);                                                            \
  }
