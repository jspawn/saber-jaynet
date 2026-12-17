// Inkling 2 (inkling2_loop) prefill NUMERICS twins, INK-NUM (docs/INKLING2.md INK-NUM). Saber's own.
// Every body here CHANGES NUMERICS against its parent (an arm, never a default without the user's word):
//
//   ink_num_fa_q<Q>p<V>  ink_fa35_wm128 (hip/ink_fa35.hip, 8 waves x 16 rows, 32-key tiles, the same tile
//       loop, band bias, online softmax and sink epilogue) with the QK^T and / or PV products on 8-bit WMMA:
//         Q = 0  QK^T on v_wmma_f32_16x16x16_bf16 (the parent's);
//         Q = 1  QK^T on v_wmma_f32_16x16x16_fp8_fp8: q e4m3 with ONE scale a query row (amax / 448 over
//                the head's 128 features), k e4m3 with ONE scale a key (amax / 448, computed when the tile
//                is staged); s = f32(dot) x sq[row] x sk[key] -- both scales factor out of the dot exactly;
//         Q = 2  QK^T on v_wmma_i32_16x16x16_iu8: the same per-row / per-key scales at amax / 127, RNE codes,
//                the exact int32 dot -> f32 x sq x sk;
//         V = 0  PV on v_wmma_f32_16x16x16_f16 (p f16, v bf16 -> f16: the parent's);
//         V = 1  PV on v_wmma_f32_16x16x16_fp8_fp8: v e4m3 with one scale a key sv = amax / 448 (staged with
//                the tile); the key scale rides on p: P8 = e4m3(p x sv[key] x 448 / St), St = the tile's
//                largest sv (wave-uniform); the accumulator lives in units of 448 / St, re-scaled with the
//                softmax correction (oacc *= corr x St_prev / St: the parent's multiply, no extra pass);
//         V = 2  PV on v_wmma_i32_16x16x16_iu8 (v signed, p unsigned): v int8 a key (amax / 127), P8 =
//                u8(p x sv / St x 255 / pm), pm = the row's largest p in the tile (a per-row-per-tile scale:
//                the WMMA's column = this lane's row, so it factors out); the tile's int32 sums -> f32 x
//                (St pm / 255) added to the f32 accumulator (64 cvt + 64 fma a tile).
//       Grid / block / arguments = ink_fa35_wm128's (grid [ceil(T / 128), H], 256 threads);
//       `ink_num_fa4_*` = the same on ink_fa35_wm's 64-row workgroup (grid [ceil(T / 64), H], 128 threads).
//   ink_num_i8r_m<WM>n<WN>_g<GM>x<GN>_<W>  ink58_i8l (hip/ink_p58.hip, the same LDS-staged tile) with ONE
//       activation scale a ROW (int8 codes over the whole K, sa = amax / 127): the int32 dot of a 32-k
//       weight block's two 16-k halves accumulates in the WMMA, then
//         W = b  (the checkpoint's int8 record, one bf16 scale a (column, 32-k block)): f += f32(z) x sw;
//                C = f x sa[row] (no weight requant);
//         W = c  (a per-COLUMN weight scale: a REQUANT of the trunk8 record): the int32 dot accumulates
//                over the whole K, C = f32(z) x sa[row] x swc[col].
// -ffp-contract=off (saber-kbuild's `ink_` row).
#include <hip/hip_runtime.h>

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

#define NM_HD 128
#define NM_PAGE 64
#define NM_KT 32
#define NKS_LD 136   // bf16 stride of a staged K row
#define NVT_LD 40    // f16 stride of a staged V^T row
#define NK8_LD 144   // byte stride of a staged 8-bit K row (128 + 16)
#define NV8_LD 48    // byte stride of a staged 8-bit V^T row (32 keys + 16)
#define NG_LD 52

__device__ __forceinline__ unsigned short nm_bf_rne(float x) {
  const unsigned u = __builtin_bit_cast(unsigned, x);
  return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float nm_bf(unsigned short u) {
  return __builtin_bit_cast(float, static_cast<unsigned>(u) << 16);
}
// max over the 16 lanes of a DPP row (the 16 lanes that hold one staged key)
__device__ __forceinline__ float nm_rowmax16(float x) {
  x = fmaxf(x, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x161, 0xF, 0xF, false)));
  x = fmaxf(x, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x162, 0xF, 0xF, false)));
  x = fmaxf(x, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x164, 0xF, 0xF, false)));
  x = fmaxf(x, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x168, 0xF, 0xF, false)));
  return x;
}
// 8 values x inv -> 8 codes (fp8 e4m3 RNE when F8, else int8 RNE), packed little-endian in 2 dwords
template <bool F8>
__device__ __forceinline__ i32x2 nm_codes8(const float* x, float inv) {
  if (F8) {
    int a = __builtin_amdgcn_cvt_pk_fp8_f32(x[0] * inv, x[1] * inv, 0, false);
    a = __builtin_amdgcn_cvt_pk_fp8_f32(x[2] * inv, x[3] * inv, a, true);
    int b = __builtin_amdgcn_cvt_pk_fp8_f32(x[4] * inv, x[5] * inv, 0, false);
    b = __builtin_amdgcn_cvt_pk_fp8_f32(x[6] * inv, x[7] * inv, b, true);
    return i32x2{a, b};
  }
  unsigned w[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    unsigned acc = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) acc |= ((unsigned)(int)__builtin_rintf(x[4 * h + e] * inv) & 0xFFu) << (8 * e);
    w[h] = acc;
  }
  return i32x2{(int)w[0], (int)w[1]};
}
__device__ __forceinline__ unsigned nm_code1(float x, float inv, bool f8) {
  if (f8) return (unsigned)__builtin_amdgcn_cvt_pk_fp8_f32(x * inv, 0.f, 0, false) & 0xFFu;
  return (unsigned)(int)__builtin_rintf(x * inv) & 0xFFu;
}

template <int NW, int QM, int VM>
__device__ __forceinline__ void num_fa_body(
    const unsigned short* __restrict__ q, int ld_q, const unsigned short* __restrict__ k_pool,
    const unsigned short* __restrict__ v_pool, const int* __restrict__ table, int table_ld,
    const int* __restrict__ row_seq, const int* __restrict__ row_pos, const float* __restrict__ rp,
    int ld_rp, const unsigned short* __restrict__ P, const float* __restrict__ sink, int ld_sink,
    float* __restrict__ o, int ld_o, int T, int H, int KV, int extent, int window) {
  constexpr bool Q8 = QM != 0, V8 = VM != 0;
  constexpr float QMAX = QM == 1 ? 448.f : 127.f;
  constexpr float VMAX = VM == 1 ? 448.f : 127.f;
  __shared__ __attribute__((aligned(16))) unsigned char KsB[Q8 ? NM_KT * NK8_LD : NM_KT * NKS_LD * 2];
  __shared__ __attribute__((aligned(16))) unsigned char VtB[V8 ? NM_HD * NV8_LD : NM_HD * NVT_LD * 2];
  __shared__ __attribute__((aligned(16))) float Sk[NM_KT], Sv[NM_KT];
  __shared__ __attribute__((aligned(16))) float Gs[NW][16][NG_LD];
  unsigned short(*Ks)[NKS_LD] = reinterpret_cast<unsigned short(*)[NKS_LD]>(KsB);
  _Float16(*Vt)[NVT_LD] = reinterpret_cast<_Float16(*)[NVT_LD]>(VtB);
  unsigned char(*K8)[NK8_LD] = reinterpret_cast<unsigned char(*)[NK8_LD]>(KsB);
  unsigned char(*V8t)[NV8_LD] = reinterpret_cast<unsigned char(*)[NV8_LD]>(VtB);
  constexpr int ROWS = 16 * NW, NT = 32 * NW, NC = (NM_KT * 16) / NT;
  const int tid = threadIdx.x, lane = tid & 31;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int l16 = lane & 15, hh = lane >> 4;
  const int h = blockIdx.y, kvh = h / (H / KV);
  const int C = KV * NM_HD;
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
  i32x2 q8[8];
  float qscale = 1.f;
  {
    const uint4* qp = reinterpret_cast<const uint4*>(q + (long)r * ld_q + h * NM_HD + 8 * hh);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) qf[ks] = __builtin_bit_cast(bf16x8, qp[2 * ks]);
    if (Q8) {
      float am = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks)
#pragma unroll
        for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf((float)qf[ks][e]));
      am = fmaxf(am, __shfl_xor(am, 16, 32));
      const float inv = am > 0.f ? QMAX / am : 0.f;
      qscale = am > 0.f ? am / QMAX : 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        float x[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = (float)qf[ks][e];
        q8[ks] = nm_codes8<QM == 1>(x, inv);
      }
    }
  }
  bf16x8 rhi, rlo;
  {
    unsigned short a[8], b[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float x = rp[(long)r * ld_rp + h * 16 + 8 * hh + e];
      a[e] = nm_bf_rne(x);
      b[e] = nm_bf_rne(x - nm_bf(a[e]));
    }
    rhi = __builtin_bit_cast(bf16x8, a);
    rlo = __builtin_bit_cast(bf16x8, b);
  }
  const float LOG2E = 1.4426950408889634f;
  const float scale = 0.08838834764831845f;
  const float qsc = Q8 ? scale * qscale : scale;
  float m = -INFINITY, l = 0.f;
  float st_prev = 1.f;
  f32x8 oacc[8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) oacc[dt] = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int lo0 = window > 0 ? max(0, pos_first - window + 1) : 0;
  const int jbeg = lo0 & ~(NM_KT - 1);
  uint4 kr[NC], vr[NC];
  auto load = [&](int j0) {
#pragma unroll
    for (int i = 0; i < NC; ++i) {
      const int c = tid + NT * i, key = c >> 4, part = c & 15;
      const int j = j0 + key;
      if (j <= pos_last) {
        const long row = (long)table[(long)sq * table_ld + j / NM_PAGE] * NM_PAGE + j % NM_PAGE;
        const long off = row * C + kvh * NM_HD + part * 8;
        kr[i] = *reinterpret_cast<const uint4*>(k_pool + off);
        vr[i] = *reinterpret_cast<const uint4*>(v_pool + off);
      } else {
        kr[i] = uint4{0u, 0u, 0u, 0u};
        vr[i] = uint4{0u, 0u, 0u, 0u};
      }
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < NC; ++i) {
      const int c = tid + NT * i, key = c >> 4, part = c & 15;
      const unsigned kw[4] = {kr[i].x, kr[i].y, kr[i].z, kr[i].w};
      const unsigned wv[4] = {vr[i].x, vr[i].y, vr[i].z, vr[i].w};
      if (Q8) {
        float x[8], am = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          x[2 * u] = nm_bf((unsigned short)(kw[u] & 0xFFFFu));
          x[2 * u + 1] = nm_bf((unsigned short)(kw[u] >> 16));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(x[e]));
        am = nm_rowmax16(am);   // the 16 lanes of this key (part = lane & 15)
        const float inv = am > 0.f ? QMAX / am : 0.f;
        *reinterpret_cast<i32x2*>(&K8[key][part * 8]) = nm_codes8<QM == 1>(x, inv);
        if (part == 0) Sk[key] = am > 0.f ? am / QMAX : 0.f;
      } else {
        *reinterpret_cast<uint4*>(&Ks[key][part * 8]) = kr[i];
      }
      if (V8) {
        float x[8], am = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          x[2 * u] = nm_bf((unsigned short)(wv[u] & 0xFFFFu));
          x[2 * u + 1] = nm_bf((unsigned short)(wv[u] >> 16));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(x[e]));
        am = nm_rowmax16(am);
        const float inv = am > 0.f ? VMAX / am : 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) V8t[part * 8 + e][key] = (unsigned char)nm_code1(x[e], inv, VM == 1);
        if (part == 0) Sv[key] = am > 0.f ? am / VMAX : 0.f;
      } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          Vt[part * 8 + 2 * u][key] = (_Float16)nm_bf((unsigned short)(wv[u] & 0xFFFFu));
          Vt[part * 8 + 2 * u + 1][key] = (_Float16)nm_bf((unsigned short)(wv[u] >> 16));
        }
      }
    }
  };
  load(jbeg);
  for (int j0 = jbeg; j0 <= pos_last; j0 += NM_KT) {
    __syncthreads();
    store();
    __syncthreads();
    if (j0 + NM_KT <= pos_last) load(j0 + NM_KT);
    if (!wlive || j0 > pw15 || j0 + NM_KT - 1 < lw0) continue;
    f32x8 sc[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      if (QM == 0) {
        f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const bf16x8 kf = *reinterpret_cast<const bf16x8*>(&Ks[16 * s + l16][16 * ks + 8 * hh]);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kf, qf[ks], acc);
        }
        sc[s] = acc;
      } else if (QM == 1) {
        f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const i32x2 kf = *reinterpret_cast<const i32x2*>(&K8[16 * s + l16][16 * ks + 8 * hh]);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(kf, q8[ks], acc);
        }
        sc[s] = acc;
      } else {
        i32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const i32x2 kf = *reinterpret_cast<const i32x2*>(&K8[16 * s + l16][16 * ks + 8 * hh]);
          acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kf, true, q8[ks], acc, false);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) sc[s][e] = (float)acc[e];
      }
    }
    const int dbase = pw0 - j0 - (NM_KT - 1);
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
    float skv[2][8];
    if (Q8) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const f32x4 a = *reinterpret_cast<const f32x4*>(&Sk[16 * s + 8 * hh]);
        const f32x4 b = *reinterpret_cast<const f32x4*>(&Sk[16 * s + 8 * hh + 4]);
        skv[s][0] = a[0]; skv[s][1] = a[1]; skv[s][2] = a[2]; skv[s][3] = a[3];
        skv[s][4] = b[0]; skv[s][5] = b[1]; skv[s][6] = b[2]; skv[s][7] = b[3];
      }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int kj = j0 + 16 * s + 8 * hh + e;
        float v = Q8 ? (sc[s][e] * qsc) * skv[s][e] : sc[s][e] * scale;
        if (bias) {
          const int dd = min(max(l16 - 16 * s - 8 * hh - e + (NM_KT - 1), 0), 47);
          v = v + Gs[w][l16][dd];
        }
        v = (kj <= prow && kj >= plo) ? v * LOG2E : -INFINITY;
        sc[s][e] = v;
        mx = fmaxf(mx, v);
      }
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    const float mn = fmaxf(m, mx);
    const float mu = (mn == -INFINITY) ? 0.f : mn;
    const float corr = exp2f(m - mu);
    float rs = 0.f;
    float pr[2][8];
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        pr[s][e] = exp2f(sc[s][e] - mu);
        rs += pr[s][e];
      }
    rs += __shfl_xor(rs, 16, 32);
    l = l * corr + rs;
    m = mn;
    if (VM == 0) {
      f16x8 pf[2];
#pragma unroll
      for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int e = 0; e < 8; ++e) pf[s][e] = (_Float16)pr[s][e];
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) oacc[dt] *= corr;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          const f16x8 vf = *reinterpret_cast<const f16x8*>(&Vt[16 * dt + l16][16 * s + 8 * hh]);
          oacc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf[s], oacc[dt]);
        }
      }
    } else {
      // the tile's key scales (every lane reads its 16 keys; St = the max over all 32: wave-uniform)
      float svv[2][8];
      float st = 0.f;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const f32x4 a = *reinterpret_cast<const f32x4*>(&Sv[16 * s + 8 * hh]);
        const f32x4 b = *reinterpret_cast<const f32x4*>(&Sv[16 * s + 8 * hh + 4]);
        svv[s][0] = a[0]; svv[s][1] = a[1]; svv[s][2] = a[2]; svv[s][3] = a[3];
        svv[s][4] = b[0]; svv[s][5] = b[1]; svv[s][6] = b[2]; svv[s][7] = b[3];
#pragma unroll
        for (int e = 0; e < 8; ++e) st = fmaxf(st, svv[s][e]);
      }
      st = fmaxf(st, __shfl_xor(st, 16, 32));
      if (!(st > 0.f)) st = 1.f;
      if (VM == 1) {
        const float pinv = 448.f / st;
        i32x2 p8[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          float x[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) x[e] = pr[s][e] * svv[s][e];
          p8[s] = nm_codes8<true>(x, pinv);
        }
        const float c2 = corr * (st_prev / st);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) oacc[dt] *= c2;
        st_prev = st;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
          for (int dt = 0; dt < 8; ++dt) {
            const i32x2 vf = *reinterpret_cast<const i32x2*>(&V8t[16 * dt + l16][16 * s + 8 * hh]);
            oacc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(vf, p8[s], oacc[dt]);
          }
        }
      } else {
        // u8 P with the row's own tile max pm (this lane's column of the WMMA = its row)
        float pm = 0.f;
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int e = 0; e < 8; ++e) pm = fmaxf(pm, pr[s][e] * svv[s][e]);
        pm = fmaxf(pm, __shfl_xor(pm, 16, 32));
        const float pinv = pm > 0.f ? 255.f / pm : 0.f;
        i32x2 p8[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          unsigned wd[2];
#pragma unroll
          for (int hw = 0; hw < 2; ++hw) {
            unsigned acc = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e)
              acc |= ((unsigned)__builtin_rintf(pr[s][4 * hw + e] * svv[s][4 * hw + e] * pinv) & 0xFFu) << (8 * e);
            wd[hw] = acc;
          }
          p8[s] = i32x2{(int)wd[0], (int)wd[1]};
        }
        const float fs = pm / 255.f;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          i32x8 z = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            const i32x2 vf = *reinterpret_cast<const i32x2*>(&V8t[16 * dt + l16][16 * s + 8 * hh]);
            z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vf, false, p8[s], z, false);
          }
#pragma unroll
          for (int e = 0; e < 8; ++e) oacc[dt][e] = oacc[dt][e] * corr + (float)z[e] * fs;
        }
      }
    }
  }
  const int row = tw0 + l16;
  if (!wlive || row > tl) return;
  const float sk = sink[(long)row * ld_sink + h] * LOG2E;
  const float mf = fmaxf(m, sk);
  const float c = exp2f(m - mf);
  const float lf = l * c + exp2f(sk - mf);
  const float f = VM == 1 ? (c / lf) * (st_prev / 448.f) : c / lf;
  float* op = o + (long)row * ld_o + h * NM_HD + 8 * hh;
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    float4* p4 = reinterpret_cast<float4*>(op + 16 * dt);
    p4[0] = float4{oacc[dt][0] * f, oacc[dt][1] * f, oacc[dt][2] * f, oacc[dt][3] * f};
    p4[1] = float4{oacc[dt][4] * f, oacc[dt][5] * f, oacc[dt][6] * f, oacc[dt][7] * f};
  }
}

#define NUM_FA(NAME, QM, VM) NUM_FAW(NAME, 8, QM, VM)
#define NUM_FAW(NAME, NW, QM, VM)                                                                    \
  extern "C" __global__ __launch_bounds__(32 * NW) void NAME(                                      \
      const unsigned short* __restrict__ q, int ld_q, const unsigned short* __restrict__ k_pool,   \
      const unsigned short* __restrict__ v_pool, const int* __restrict__ table, int table_ld,      \
      const int* __restrict__ row_seq, const int* __restrict__ row_pos, const float* __restrict__ rp, \
      int ld_rp, const unsigned short* __restrict__ P, const float* __restrict__ sink, int ld_sink, \
      float* __restrict__ o, int ld_o, int T, int H, int KV, int extent, int window) {             \
    num_fa_body<NW, QM, VM>(q, ld_q, k_pool, v_pool, table, table_ld, row_seq, row_pos, rp, ld_rp, P, \
                           sink, ld_sink, o, ld_o, T, H, KV, extent, window);                      \
  }
NUM_FA(ink_num_fa_q0p0, 0, 0)   // the parent's program (the twin's byte-equal check)
NUM_FA(ink_num_fa_q0p1, 0, 1)
NUM_FA(ink_num_fa_q1p0, 1, 0)   // A1
NUM_FA(ink_num_fa_q1p1, 1, 1)   // A2
NUM_FA(ink_num_fa_q2p0, 2, 0)   // A3
NUM_FA(ink_num_fa_q2p1, 2, 1)   // A3 + fp8 PV
NUM_FA(ink_num_fa_q2p2, 2, 2)   // A4
// the same variants on ink_fa35_wm's 64 rows a workgroup (4 waves): the engine's first 2,048-row chunk
// the 64-row byte twin is probe-only (`-DINKNUM_TWIN`, tools/capture/inknum): the templated parent at NW 4
// spills one VGPR (the shipped wm's own register pressure, ISA51), which no shipped object may carry
#ifdef INKNUM_TWIN
NUM_FAW(ink_num_fa4_q0p0, 4, 0, 0)
#endif
NUM_FAW(ink_num_fa4_q0p1, 4, 0, 1)
NUM_FAW(ink_num_fa4_q1p0, 4, 1, 0)
NUM_FAW(ink_num_fa4_q1p1, 4, 1, 1)
NUM_FAW(ink_num_fa4_q2p0, 4, 2, 0)
NUM_FAW(ink_num_fa4_q2p1, 4, 2, 1)
NUM_FAW(ink_num_fa4_q2p2, 4, 2, 2)

// ------------------------------------------------------------------------------------------------
// ink_num_q8r: per-ROW int8 activation codes (sa = amax / 127 over the row's K, RNE): one workgroup a row.
extern "C" __global__ __launch_bounds__(256) void ink_num_q8r(const float* __restrict__ x, int ldx,
                                                             unsigned char* __restrict__ qa,
                                                             float* __restrict__ sa, int K) {
  __shared__ float red[8];
  const int m = blockIdx.x, tid = threadIdx.x;
  const float* xr = x + (long)m * ldx;
  float am = 0.f;
  for (int k = tid; k < K; k += 256) am = fmaxf(am, fabsf(xr[k]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  if ((tid & 31) == 0) red[tid >> 5] = am;
  __syncthreads();
  am = red[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) am = fmaxf(am, red[i]);
  const float inv = am > 0.f ? 127.f / am : 0.f;
  for (int k = tid; k < K; k += 256) qa[(long)m * K + k] = (unsigned char)(int)__builtin_rintf(xr[k] * inv);
  if (tid == 0) sa[m] = am / 127.f;
}

#define NM_LP 80
__device__ __forceinline__ i32x8 nm_wmma8(i32x2 a, i32x2 b, i32x8 c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
// WB = true: per (column, 32-k block) bf16 weight scales (the trunk8 record, `sc` / `ldsc` as ink58_i8l);
// WB = false: one f32 scale a column (`swc`), the int32 dot over the whole K.
template <int WM, int WN, int GM, int GN, bool WB>
__device__ __forceinline__ void num_i8r_body(const unsigned char* __restrict__ qa, const float* __restrict__ sa,
                                             const unsigned char* __restrict__ w, int ldw,
                                             const unsigned short* __restrict__ sc, int ldsc,
                                             const float* __restrict__ swc, float* __restrict__ c, int ldc,
                                             int M, int N, int K, int acc, unsigned char* lds) {
#pragma clang fp contract(off)
  constexpr int BM = 16 * WM * GM, BN = 16 * WN * GN, NT = 32 * GM * GN;
  constexpr int AS = BM * NM_LP, WS = BN * NM_LP, SS = WB ? 2 * BN * 4 : 0;
  constexpr int STG = AS + WS + SS;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int wm = wave / GN, wn = wave - wm * GN;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int l16 = lane & 15, h = lane >> 4;
  const int nst = K >> 6;
  constexpr int NBLK = 2 * (BM + BN);
  constexpr int PER = (NBLK + NT - 1) / NT;
  i32x4 rx[PER], ry[PER];
  unsigned rs = 0;
  auto gload = [&](int st) {
    const int k0 = st * 64;
#pragma unroll
    for (int q = 0; q < PER; ++q) {
      const int u = tid + q * NT;
      if (u < 2 * BM) {
        const int row = u >> 1, blk = u & 1;
        const unsigned char* src = qa + (long)min(m0 + row, M - 1) * K + k0 + blk * 32;
        rx[q] = *(const i32x4*)src;
        ry[q] = *(const i32x4*)(src + 16);
      } else if (u < NBLK) {
        const int v = u - 2 * BM, col = v >> 1, blk = v & 1;
        const unsigned char* src = w + (long)(n0 + col) * ldw + k0 + blk * 32;
        rx[q] = *(const i32x4*)src;
        ry[q] = *(const i32x4*)(src + 16);
      }
    }
    if (WB && tid < BN) rs = *(const unsigned*)(sc + (long)(n0 + tid) * ldsc + (k0 >> 5));
  };
  auto lstore = [&](int so) {
#pragma unroll
    for (int q = 0; q < PER; ++q) {
      const int u = tid + q * NT;
      if (u < NBLK) {
        const bool isa = u < 2 * BM;
        const int v = isa ? u : u - 2 * BM;
        const int d = so + (isa ? 0 : AS) + (v >> 1) * NM_LP + (v & 1) * 32;
        *(i32x4*)(lds + d) = i32x4{rx[q].x, rx[q].y, ry[q].x, ry[q].y};
        *(i32x4*)(lds + d + 16) = i32x4{rx[q].z, rx[q].w, ry[q].z, ry[q].w};
      }
    }
    if (WB && tid < BN) {
      float* sl = (float*)(lds + so + AS + WS);
      sl[tid] = __builtin_bit_cast(float, rs << 16);
      sl[BN + tid] = __builtin_bit_cast(float, rs & 0xFFFF0000u);
    }
  };
  float f[WM][WN][8];
  i32x8 zc[WM][WN];
#pragma unroll
  for (int i = 0; i < WM; ++i)
#pragma unroll
    for (int j = 0; j < WN; ++j) {
      zc[i][j] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int e = 0; e < 8; ++e) f[i][j][e] = 0.f;
    }
  gload(0);
  lstore(0);
  __syncthreads();
  for (int st = 0; st < nst; ++st) {
    const int so = (st & 1) * STG;
    if (st + 1 < nst) gload(st + 1);
    const float* sl = (const float*)(lds + so + AS + WS);
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      i32x4 af[WM], wf[WN];
      float sw[WN][8];
#pragma unroll
      for (int i = 0; i < WM; ++i)
        af[i] = *(const i32x4*)(lds + so + ((wm * WM + i) * 16 + l16) * NM_LP + blk * 32 + 16 * h);
#pragma unroll
      for (int j = 0; j < WN; ++j) {
        wf[j] = *(const i32x4*)(lds + so + AS + ((wn * WN + j) * 16 + l16) * NM_LP + blk * 32 + 16 * h);
        if (WB) {
          const f32x4 x0 = *(const f32x4*)(sl + blk * BN + (wn * WN + j) * 16 + 8 * h);
          const f32x4 x1 = *(const f32x4*)(sl + blk * BN + (wn * WN + j) * 16 + 8 * h + 4);
          sw[j][0] = x0[0]; sw[j][1] = x0[1]; sw[j][2] = x0[2]; sw[j][3] = x0[3];
          sw[j][4] = x1[0]; sw[j][5] = x1[1]; sw[j][6] = x1[2]; sw[j][7] = x1[3];
        }
      }
#pragma unroll
      for (int i = 0; i < WM; ++i) {
#pragma unroll
        for (int j = 0; j < WN; ++j) {
          if (WB) {
            i32x8 z = nm_wmma8(wf[j].xy, af[i].xy, i32x8{0, 0, 0, 0, 0, 0, 0, 0});
            z = nm_wmma8(wf[j].zw, af[i].zw, z);
#pragma unroll
            for (int e = 0; e < 8; ++e) f[i][j][e] = f[i][j][e] + (float)z[e] * sw[j][e];
          } else {
            zc[i][j] = nm_wmma8(wf[j].xy, af[i].xy, zc[i][j]);
            zc[i][j] = nm_wmma8(wf[j].zw, af[i].zw, zc[i][j]);
          }
        }
      }
    }
    if (st + 1 < nst) lstore(((st + 1) & 1) * STG);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < WM; ++i) {
    const int mo = m0 + (wm * WM + i) * 16 + l16;
    if (mo >= M) continue;
    const float sr = sa[mo];
#pragma unroll
    for (int j = 0; j < WN; ++j) {
      const int nb = n0 + (wn * WN + j) * 16 + 8 * h;
      float* op = c + (long)mo * ldc + nb;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v = WB ? f[i][j][e] * sr : ((float)zc[i][j][e] * sr) * swc[nb + e];
        op[e] = acc ? op[e] + v : v;
      }
    }
  }
}

#define NUM_I8R(WM, WN, GM, GN, WB, TAG)                                                                   \
  extern "C" __global__ __launch_bounds__(32 * GM * GN) void ink_num_i8r_m##WM##n##WN##_g##GM##x##GN##_##TAG( \
      const unsigned char* __restrict__ qa, const float* __restrict__ sa,                                     \
      const unsigned char* __restrict__ w, int ldw, const unsigned short* __restrict__ sc, int ldsc,          \
      const float* __restrict__ swc, float* __restrict__ c, int ldc, int M, int N, int K, int acc) {          \
    __shared__ __attribute__((aligned(16))) unsigned char lds[2 * ((16 * WM * GM + 16 * WN * GN) * NM_LP       \
                                                               + (WB ? 2 * 16 * WN * GN * 4 : 0))];           \
    num_i8r_body<WM, WN, GM, GN, WB>(qa, sa, w, ldw, sc, ldsc, swc, c, ldc, M, N, K, acc, lds);               \
  }
NUM_I8R(2, 1, 4, 4, true, b)
NUM_I8R(1, 2, 4, 2, true, b)
NUM_I8R(2, 1, 4, 4, false, c)
NUM_I8R(1, 2, 4, 2, false, c)
