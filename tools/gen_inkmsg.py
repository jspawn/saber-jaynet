#!/usr/bin/env python3
"""INK-MSG: derive the Inkling message-gate megafusion (`hip/ink_msg.hip`) from its three parents' source.

  ink29_msg_norm2 (ink_p29.hip)  +  ink35_gemm_bws_s6 (ink_fa35.hip)  +  ink37_msg_out_r8 (ink_p37.hip)
  -> ink_mg_t16[_c2]: ONE launch a gate on a 16-row tile (the bws_s6 m-tile), no [T, 2D] / [T, 64]
     intermediate in global memory:
       phase 1  norm2's sums: virtual thread tid's 9 columns tid + 256 i in order, the xor butterfly (on DPP /
                permlanex16: the same partner, the same add), red[0] + .. + red[7] in order, then norm2's
                expression for the row's two scales;
       phase 2  bws_s6's six slices (slice w = wave w, K 768 each, k ascending in 16s) on its operands: x = the
                norm2 value (h or m x its scale, the same f32 multiply), bws_cvt's hi + lo bf16, the weight
                bf16 as stored, two WMMAs a 16-k step in bws_s6's operand order; slices 1..5 through LDS and
                added to slice 0 in order -> z [16, 64] in LDS;
       phase 3  msg_out_r8's dot (j ascending, one rounding a multiply and an add) and output expression on
                the tile's rows, the column's forget / gain weights unpacked once per 16 rows.
     Every output byte == the 3-launch chain (`tools/capture/inkmsg/msg_probe.py`, the oracle).
     Barriers are LDS-only (nothing written to global is read back inside a launch); loads are clamped
     (branchless); _c2 splits the 2,304 output columns over two workgroups (phases 1-2 run in both).
Its own translation unit (FN86c). `--check` = the committed file == this derivation.
  tools/gen_inkmsg.py [--check]
"""
import os
import sys

HIP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "crates", "saber-kernels", "hip")


def rd(n):
    return open(os.path.join(HIP, n)).read()


def cut(s, a, b):
    i = s.index(a)
    j = s.index(b, i)
    return s[i:j]


def need(s, *lines):
    for x in lines:
        assert s.count(x) >= 1, x


def parents():
    fa = rd("ink_fa35.hip")
    p29 = rd("ink_p29.hip")
    p37 = rd("ink_p37.hip")
    dpp = rd("ink_dpp2.hip")
    # the parents' arithmetic this derivation reproduces (a parent edit that moves one fails here)
    norm2 = cut(p29, 'void ink29_msg_norm2(', "\n}\n")
    need(norm2, "sh = sh + hv[i] * hv[i];", "sm = sm + mv[i] * mv[i];",
         "const float rh = 1.0f / sqrtf(m29_sum256(sh, red) / (float)M29_D + eps);",
         "const float rm = 1.0f / sqrtf(m29_sum256(sm, red) / (float)M29_D + eps);",
         "out[(long)t * 2 * M29_D + tid + 256 * i] = hv[i] * rh;",
         "out[(long)t * 2 * M29_D + M29_D + tid + 256 * i] = mv[i] * rm;")
    s256 = cut(p29, "__device__ __forceinline__ float m29_sum256(", "\n}\n")
    need(s256, "for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);", "if (lane == 0) red[w] = v;",
         "float s = red[0];", "for (int i = 1; i < 8; ++i) s = s + red[i];")
    need(p29, "#define M29_D 2304", "#define M29_PER 9")
    bws = cut(fa, "void ink35_gemm_bws_s6(", "\n}\n")
    need(bws, "constexpr int S = 6;", "for (int k = k_lo; k < k_lo + ks; k += 16) {",
         "const float4 a0 = *reinterpret_cast<const float4*>(ap + k);",
         "const float4 a1 = *reinterpret_cast<const float4*>(ap + k + 4);",
         "bws_cvt(a0, a1, hi, lo);",
         "acc8 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wf, hi, acc8);",
         "acc8 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wf, lo, acc8);",
         "for (int s = 1; s < S; ++s) {", "acc8[0] += x0.x;", "const int n = n0 + 8 * hh + e;")
    mo = cut(p37, "void ink37_msg_out_r8(", "\n}\n")
    need(mo, "f = f + zs[r][j] * lo16_37(fw[q]);", "g = g + zs[r][j] * lo16_37(gw[q]);",
         "f = f + zs[r][j + 1] * hi16_37(fw[q]);", "g = g + zs[r][j + 1] * hi16_37(gw[q]);",
         "o[(long)t * ld_o + c] = (1.0f - tanhf(f)) * hv + tanhf(g) * mv;")
    need(p37, "#define MO_Z 64")
    helpers = (cut(fa, "typedef __bf16 bf16x8", "typedef _Float16") +
               cut(fa, "typedef float f32x8", "\n") + "\n\n" +
               cut(fa, "__device__ __forceinline__ unsigned short wm_bf_rne(", "\n}\n") + "\n}\n" +
               cut(fa, "__device__ __forceinline__ float wm_bf(", "\n}\n") + "\n}\n" +
               cut(fa, "__device__ __forceinline__ void bws_cvt(", "\n}\n") + "\n}\n" +
               cut(p37, "__device__ __forceinline__ float lo16_37(", "\n") + "\n" +
               cut(p37, "__device__ __forceinline__ float hi16_37(", "\n") + "\n" +
               cut(dpp, "__device__ __forceinline__ float d2_xor(", "\n}\n") + "\n}\n" +
               cut(dpp, "__device__ __forceinline__ void d2_barrier(", "\n}\n") + "\n}\n")
    return helpers


BODY = r'''
#define MG_D 2304          // ink_p29's M29_D
#define MG_PER 9           // ink_p29's M29_PER
#define MG_Z 64            // ink_p37's MO_Z (Wd rows)
#define MG_K (2 * MG_D)    // bws_s6's K
#define MG_KS (MG_K / 6)   // bws_s6's slice

template <int CS, int NT>
__device__ __forceinline__ void mg_body(const float* __restrict__ h, int ld_h, const float* __restrict__ m,
                                        int ld_m, const unsigned short* __restrict__ wd,
                                        const unsigned short* __restrict__ wf,
                                        const unsigned short* __restrict__ wg, float* __restrict__ o, int ld_o,
                                        int T, float eps) {
  __shared__ float red[16][2][8];
  __shared__ float rs[16][2];
  __shared__ float part[5][4][256];
  __shared__ float zs[16][MG_Z];
  const int tid = threadIdx.x, lane = tid & 31;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int t0 = blockIdx.x * 16;
  const float* __restrict__ hg = (const float*)__builtin_assume_aligned(h, 16);
  const float* __restrict__ mg = (const float*)__builtin_assume_aligned(m, 16);
  // ---- phase 1: ink29_msg_norm2's sums (thread tid's 9 columns in order, the xor butterfly, red[0..7] in order);
  //      NT / 256 groups of 256 threads, group g takes rows g, g + NT / 256, ... (each row on norm2's 256-thread map)
  constexpr int G = NT / 256;
  const int vt = tid & 255, vw = w & 7;
#pragma unroll 2
  for (int k = 0; k < (16 + G - 1) / G; ++k) {
    const int r = (tid >> 8) + G * k;
    if (G * ((16 + G - 1) / G) != 16 && r >= 16) break;   // wave-uniform
    const int t = min(t0 + r, T - 1);
    float hv[MG_PER], mv[MG_PER], sh = 0.f, sm = 0.f;
#pragma unroll
    for (int i = 0; i < MG_PER; ++i) {
      hv[i] = hg[(long)t * ld_h + vt + 256 * i];
      mv[i] = mg[(long)t * ld_m + vt + 256 * i];
    }
#pragma unroll
    for (int i = 0; i < MG_PER; ++i) {
      sh = sh + hv[i] * hv[i];
      sm = sm + mv[i] * mv[i];
    }
#pragma unroll
    for (int o5 = 16; o5 > 0; o5 >>= 1) {
      sh += d2_xor(sh, o5, 32);
      sm += d2_xor(sm, o5, 32);
    }
    if (lane == 0) {
      red[r][0][vw] = sh;
      red[r][1][vw] = sm;
    }
  }
  d2_barrier();
  if (tid < 32) {
    const int r = tid >> 1, x = tid & 1;
    float s = red[r][x][0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s = s + red[r][x][i];
    rs[r][x] = 1.0f / sqrtf(s / (float)MG_D + eps);
  }
  d2_barrier();
  // ---- phase 2: ink35_gemm_bws_s6, slice w (k [w * 768, w * 768 + 768)), the four 16-column n-tiles
  const int l16 = lane & 15, hh = lane >> 4;
  f32x8 acc[4];
  if (w < 6) {
    const int row = min(t0 + l16, T - 1);
    const bool hs = w < 3;
    const float sc = rs[l16][hs ? 0 : 1];
    const float* ap = (hs ? hg + (long)row * ld_h : mg + (long)row * ld_m) + (w % 3) * MG_KS + 8 * hh;
    const unsigned short* wp = wd + (long)l16 * MG_K + w * MG_KS + 8 * hh;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
    for (int k = 0; k < MG_KS; k += 16) {
      const float4 x0 = *reinterpret_cast<const float4*>(ap + k);
      const float4 x1 = *reinterpret_cast<const float4*>(ap + k + 4);
      uint4 wv[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) wv[nt] = *reinterpret_cast<const uint4*>(wp + (long)nt * 16 * MG_K + k);
      const float4 a0 = float4{x0.x * sc, x0.y * sc, x0.z * sc, x0.w * sc};
      const float4 a1 = float4{x1.x * sc, x1.y * sc, x1.z * sc, x1.w * sc};
      bf16x8 hi, lo;
      bws_cvt(a0, a1, hi, lo);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const bf16x8 wf8 = __builtin_bit_cast(bf16x8, wv[nt]);
        acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wf8, hi, acc[nt]);
        acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(wf8, lo, acc[nt]);
      }
    }
    if (w > 0) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float4* p = reinterpret_cast<float4*>(&part[w - 1][nt][lane * 8]);
        p[0] = float4{acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]};
        p[1] = float4{acc[nt][4], acc[nt][5], acc[nt][6], acc[nt][7]};
      }
    }
  }
  d2_barrier();
  if (w == 0) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int s = 1; s < 6; ++s) {
        const float4* p = reinterpret_cast<const float4*>(&part[s - 1][nt][lane * 8]);
        const float4 x0 = p[0], x1 = p[1];
        acc[nt][0] += x0.x; acc[nt][1] += x0.y; acc[nt][2] += x0.z; acc[nt][3] += x0.w;
        acc[nt][4] += x1.x; acc[nt][5] += x1.y; acc[nt][6] += x1.z; acc[nt][7] += x1.w;
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) zs[l16][nt * 16 + 8 * hh + e] = acc[nt][e];
    }
  }
  d2_barrier();
  // ---- phase 3: ink37_msg_out_r8's dot and output on the tile's rows
  const int nr = min(16, T - t0);
  constexpr int CPT = (MG_D / CS + NT - 1) / NT;
  for (int ci = 0; ci < CPT; ++ci) {
    const int cl = ci * NT + tid;
    if (cl >= MG_D / CS) break;   // wave-uniform (NT, MG_D / CS are multiples of 32)
    const int c = blockIdx.y * (MG_D / CS) + cl;
    uint4 f4[8], g4[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      f4[i] = *reinterpret_cast<const uint4*>(wf + (long)c * MG_Z + 8 * i);
      g4[i] = *reinterpret_cast<const uint4*>(wg + (long)c * MG_Z + 8 * i);
    }
    // the column's 128 weights unpacked once (lo16 / hi16) for the tile's rows, one row at a time
    float fl[MG_Z], gl[MG_Z];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned fw[4] = {f4[i].x, f4[i].y, f4[i].z, f4[i].w};
      const unsigned gw[4] = {g4[i].x, g4[i].y, g4[i].z, g4[i].w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        fl[8 * i + 2 * q] = lo16_37(fw[q]);
        gl[8 * i + 2 * q] = lo16_37(gw[q]);
        fl[8 * i + 2 * q + 1] = hi16_37(fw[q]);
        gl[8 * i + 2 * q + 1] = hi16_37(gw[q]);
      }
    }
    for (int r = 0; r < nr; ++r) {
      const int t = t0 + r;
      const float hv = hg[(long)t * ld_h + c], mv = mg[(long)t * ld_m + c];
      float f = 0.f, g = 0.f;
#pragma unroll
      for (int j = 0; j < MG_Z; j += 4) {
        const float4 z4 = *reinterpret_cast<const float4*>(&zs[r][j]);
        const float zv[4] = {z4.x, z4.y, z4.z, z4.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          f = f + zv[u] * fl[j + u];
          g = g + zv[u] * gl[j + u];
        }
      }
      o[(long)t * ld_o + c] = (1.0f - tanhf(f)) * hv + tanhf(g) * mv;
    }
  }
}

#define MG_KERNEL(NAME, CS, NT)                                                                            \
  extern "C" __global__ __launch_bounds__(NT) void NAME(                                              \
      const float* __restrict__ h, int ld_h, const float* __restrict__ m, int ld_m,                    \
      const unsigned short* __restrict__ wd, const unsigned short* __restrict__ wf,                    \
      const unsigned short* __restrict__ wg, float* __restrict__ o, int ld_o, int T, float eps) {      \
    mg_body<CS, NT>(h, ld_h, m, ld_m, wd, wf, wg, o, ld_o, T, eps);                                        \
  }
// grid [ceil(T / 16), CS], block NT; h / m [T, ld] f32 (ld = D = 2,304), Wd [64, 2D] bf16, Wf / Wg [D, 64] bf16
// _n768 = 768 threads a workgroup (phase 1 on 3 row groups, phase 3 on 768 columns at a time); the probe's c3 (columns over
// three workgroups) and n512 measured slower and are not built (LEDGER INK-MSG)
MG_KERNEL(ink_mg_t16, 1, 256)
MG_KERNEL(ink_mg_t16_n768, 1, 768)
'''

HDR = ("// GENERATED by tools/gen_inkmsg.py from ink_p29.hip (ink29_msg_norm2), ink_fa35.hip (ink35_gemm_bws_s6),\n"
       "// ink_p37.hip (ink37_msg_out_r8) and ink_dpp2.hip (the DPP helpers) -- do not edit; `tools/gen_inkmsg.py --check`\n"
       "// proves it.\n"
       "// INK-MSG (`--ink-fuse mg`): the Inkling prefill message gate in ONE launch a gate, byte-equal to the 3-launch\n"
       "// chain (norm2 -> bws_s6 -> msg_out_r8) on every output byte. Built with -ffp-contract=off (saber-kbuild's\n"
       "// `ink_` rule) like every parent.\n"
       "#include <hip/hip_runtime.h>\n\n")


def gen():
    return HDR + parents() + BODY


def main():
    t = gen()
    p = os.path.join(HIP, "ink_msg.hip")
    if "--check" in sys.argv:
        ok = os.path.exists(p) and open(p).read() == t
        print(f"ink_msg.hip: {'OK' if ok else 'DIFFERS'}")
        sys.exit(0 if ok else 1)
    open(p, "w").write(t)
    print(f"wrote ink_msg.hip ({len(t)} bytes)")


if __name__ == "__main__":
    main()
