#!/usr/bin/env python3
"""FITQ-I2: derive the GENERIC-BY-CODE expert bodies `crates/saber-kernels/hip/tqdmix.hip` and `tqdmix_back.hip` from
the committed t4 bodies (`tqd4.hip`, tools/gen_tqd4.py; `tqd4_back.hip`, tools/gen_tqd4_back.py) for FITQ-I1's
tag-5 `TqdMix` tier (a FITQ file's routed experts; FITQ by Morrowmake, Apache-2.0, docs/FITQ-GUIDE.md).

Covers ALL FITQ linear bitwidths from https://github.com/Morrowmake/fitq (FORMAT.md 1.0):
  - 0: t2     (2.0 bpw, monolithic SyAv, W=16, tb=64,  c256=32347)
  - 1: t2p5   (2.5 bpw, monolithic SyAv, W=20, tb=80,  c256=32347)
  - 2: t3     (3.0 bpw, monolithic SyAv, W=24, tb=96,  c256=32347)
  - 3: t3p5   (3.5 bpw, split Q2,        W=28, tb=112, c256=5376)
  - 4: t4     (4.0 bpw, split Q3 f=2,    W=32, tb=128, c256=7296)
  - 5: t5     (5.0 bpw, split Q3 f=3,    W=40, tb=160, c256=29312)
  - 6: t6     (6.0 bpw, split Q3 f=4,    W=48, tb=192, c256=28800)
  - 7: plain8 (8.0 bpw, rotated u8-128,  W=64, tb=256, c256=32768)

Zero-regression dispatch design:
  - `t2` (0), `t2p5` (1), and `t3` (2) share the identical `SY` decode family (`nl=4`, `c256=32347`),
    differing only in the `MIX_PLAN[cd]` row loaded once before the K-loop and the scalar tile stride
    `tb = 64 + 16 * cd`. Folding all three into a single `SY` switch arm avoids duplicating the K-loop
    for `t2`/`t2p5`, preserving VGPR count, occupancy, and I-cache footprint.
  - `plain8` (7) uses a minimal 2-load, zero-decode-op `P8` arm (`nl=2`, no `MIX_PLAN` reads).
  - Compact-xptr-aware: reads `meta = (const char*)recs[slot + 2]` and derives `WOFF`/`SOFF` from `meta`
    (supporting fixed-stride 6-bpw/8-bpw `TqdMix` and compact variable-stride VRAM slabs on TP=2 and TP=1).
  - Emits both TP=2 (`IH=256`) and TP=1 (`IH=512`, `_i512`) routed-expert symbols.

  python3 tools/gen_tqdmix.py          (write)       python3 tools/gen_tqdmix.py --check   (fail if stale)
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_tqdx as X  # noqa: E402

HIP = os.path.join(os.path.dirname(HERE), "crates", "saber-kernels", "hip")
CODES = ["t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"]  # meta idx 0..6 (idx 7 = plain8)
# FITQ 2.0 V4 codes beyond exact aliases (fq3p5->3, fq4->4, fq5->5):
#   8: fq1p75 (Q2,    L=32, wc=14, ks=7,  f=0, W=14, tb=56,  c256=3840)
#   9: fq2    (Q3,    L=32, wc=16, ks=8,  f=0, W=16, tb=64,  c256=5760)
#  10: fq2p5  (Q3,    L=32, wc=20, ks=10, f=0, W=20, tb=80,  c256=5760)
#  11: fq3    (Q2+1f, L=32, wc=16, ks=8,  f=1, W=24, tb=96,  c256=4864)
#  12: fq4p5  (Q3+2f, L=32, wc=20, ks=10, f=2, W=36, tb=144, c256=7296)
#  13: fq5p5  (Q3+4f, L=24, wc=12, ks=6,  f=4, W=44, tb=176, c256=24960)
#  14: fq6    (Q4+4f, L=32, wc=16, ks=8,  f=4, W=48, tb=192, c256=30720)
V2_TABLE_SPECS = {
    8: ("fq1p75", "Q2F0", 4, 14, 3840, 14, 7, 0, False),
    10: ("fq2p5", "Q3WF0", 4, 20, 5760, 20, 10, 0, True),
    12: ("fq4p5", "Q3WF2", 5, 36, 7296, 20, 10, 2, True),
    13: ("fq5p5", "Q3W12F4", 5, 44, 24960, 12, 6, 4, True),
}
FAM = {"sy": "SY", "q2": "Q2"}


def plan_row_v2(idx, lane):
    _, _, nl_v, tw, _, wc, ks, f, has_kb = V2_TABLE_SPECS[idx]
    n, h = lane & 15, lane >> 4
    off, sh, ka, kb = [0] * 6, [0, 0], [0, 0], [0, 0]
    fsa, fma, fsb, fmb = [0, 0], [0, 0], [0, 0], [0, 0]
    for j in range(2):
        s = 4 * n + 2 * h + j
        a, b, shj = X.win((s + 1) * ks - 32, wc)
        off[2 * j], off[2 * j + 1] = a, b
        sh[j] = shj
        ka[j] = X.K0[s & 3]
        kb[j] = X.K1[s & 3] if has_kb else 0
        if f == 2:
            off[4] = wc + (s >> 2)
            fsa[j], fma[j] = 2 * (s & 3), 0x03030303
        elif f == 4:
            off[4] = wc + (s >> 1)
            fsa[j], fma[j] = 4 * (s & 1), 0x0F0F0F0F
    assert max(off[:nl_v]) < tw
    return [4 * o for o in off] + sh + ka + kb + fsa + fma + fsb + fmb


def fam(code):
    f, _, _, _, _, fb = X.CODE[code]
    return FAM.get(f) or {2: "Q3F2", 3: "Q3F3", 4: "Q3F4"}[fb]


def mixlib():
    # MIX_PLAN[0..14] indexed directly by cd (analytic/P8 rows are zero-padded placeholders).
    rows = []
    for idx in range(15):
        if idx < len(CODES):
            c = CODES[idx]
            t = []
            for lane in range(32):
                t += X.plan_row(c, lane)
        elif idx in V2_TABLE_SPECS:
            t = []
            for lane in range(32):
                t += plan_row_v2(idx, lane)
        else:
            t = [0] * (32 * 20)
        rows.append("  {" + ", ".join(f"0x{v:X}u" for v in t) + "}")
    arm_codes = [(2, "t3"), (3, "t3p5"), (4, "t4"), (5, "t5"), (6, "t6")]
    spec_lines = [
        f"template <> struct MixC<{idx}> {{ static constexpr int fam = {fam(c)}, nl = {X.nl(c)}, "
        f"tb = {4 * X.CODE[c][1]}, c256 = {X.CODE[c][2]}; }};  // {c}"
        + (" (shared by t2/t2p5/t3)" if idx == 2 else "")
        for idx, c in arm_codes
    ]
    spec_lines.extend([
        "template <> struct MixC<7> { static constexpr int fam = P8, nl = 2, tb = 256, c256 = 32768; };  // plain8",
        "template <> struct MixC<8> { static constexpr int fam = Q2F0, nl = 4, tb = 56, c256 = 3840; };  // fq1p75",
        "template <> struct MixC<9> { static constexpr int fam = Q3F0, nl = 2, tb = 64, c256 = 5760; };  // fq2",
        "template <> struct MixC<10> { static constexpr int fam = Q3WF0, nl = 4, tb = 80, c256 = 5760; };  // fq2p5",
        "template <> struct MixC<11> { static constexpr int fam = Q2F1, nl = 3, tb = 96, c256 = 4864; };  // fq3",
        "template <> struct MixC<12> { static constexpr int fam = Q3WF2, nl = 5, tb = 144, c256 = 7296; };  // fq4p5",
        "template <> struct MixC<13> { static constexpr int fam = Q3W12F4, nl = 5, tb = 176, c256 = 24960; };  // fq5p5",
        "template <> struct MixC<14> { static constexpr int fam = Q4F4, nl = 3, tb = 192, c256 = 30720; };  // fq6",
    ])
    spec = "\n".join(spec_lines)
    return f"""// ---- FITQ-I2 + FITQ 2.0: generic-by-code decode (t2..t6, plain8, fq1p75..fq6, compact xptr-aware) ----
enum MixFam {{ SY = 0, Q2 = 1, Q3F2 = 2, Q3F3 = 3, Q3F4 = 4, P8 = 5, Q2F0 = 6, Q3F0 = 7, Q3WF0 = 8, Q2F1 = 9, Q3WF2 = 10, Q3W12F4 = 11, Q4F4 = 12 }};
template <int CD> struct MixC;
{spec}
template <int V> struct MixIC {{ static constexpr int value = V; }};
__device__ __forceinline__ long long mix_centre(int cd) {{
  switch (cd) {{
    case 0: case 1: case 2: return 32347ll;
    case 3: return 5376ll;
    case 4: case 12: return 7296ll;
    case 5: return 29312ll;
    case 6: return 28800ll;
    case 7: return 32768ll;
    case 8: return 3840ll;
    case 9: case 10: return 5760ll;
    case 11: return 4864ll;
    case 13: return 24960ll;
    case 14: return 30720ll;
    default: return 32768ll;
  }}
}}
template <int CD>
__device__ __forceinline__ int mix_tb(int cd) {{
  if constexpr (MixC<CD>::fam == SY) return 64 + 16 * cd;
  else return MixC<CD>::tb;
}}
// lane plans for trellis codes idx 0..14, 20 words/lane:
// off[6] sh[2] ka[2] kb[2] fsa[2] fma[2] fsb[2] fmb[2]
__device__ const u32 MIX_PLAN[15][32 * 20] = {{
{(',' + chr(10)).join(rows)}
}};
template <int CD>
struct PlanM {{
  static constexpr int NL = MixC<CD>::nl;
  static constexpr int FAM = MixC<CD>::fam;
  static constexpr bool HAS_KB = (FAM == Q3F2 || FAM == Q3F3 || FAM == Q3F4 || FAM == Q3F0 || FAM == Q3WF0 || FAM == Q3WF2 || FAM == Q3W12F4 || FAM == Q4F4);
  static constexpr bool HAS_FSA = (FAM == Q2 || FAM == Q3F2 || FAM == Q3F3 || FAM == Q3F4 || FAM == Q2F1 || FAM == Q3WF2 || FAM == Q3W12F4 || FAM == Q4F4);
  u32 off[NL];
  u32 sh[FAM != P8 ? 2 : 1];
  u32 ka[FAM != P8 ? 2 : 1];
  u32 kb[HAS_KB ? 2 : 1];
  u32 fsa[HAS_FSA ? 2 : 1];
  __device__ __forceinline__ PlanM(int lane, int cd) {{
    if constexpr (FAM == P8) {{
      const int n = lane & 15, h = lane >> 4;
      off[0] = (u32)(4 * n + 2 * h) * 4u;
      off[1] = off[0] + 4u;
      sh[0] = ka[0] = kb[0] = fsa[0] = 0u;
    }} else if constexpr (FAM == Q3F0) {{
      // Analytic Q3 coarse-only plan (fq2, zero MIX_PLAN loads).
      const int n = lane & 15, h = lane >> 4;
      off[0] = (u32)((n + 15) & 15) * 4u;
      off[1] = (u32)n * 4u;
      sh[0] = h ? 8u : 24u; sh[1] = h ? 0u : 16u;
      ka[0] = q3k0(2 * h); ka[1] = q3k0(2 * h + 1);
      kb[0] = q3k1(2 * h); kb[1] = q3k1(2 * h + 1);
      fsa[0] = 0u;
    }} else if constexpr (FAM == Q2F1) {{
      // Analytic Q2 + 1-bit fine plan (fq3, zero MIX_PLAN loads).
      const int n = lane & 15, h = lane >> 4;
      off[0] = (u32)((n + 15) & 15) * 4u;
      off[1] = (u32)n * 4u;
      off[2] = (u32)(16 + (n >> 1)) * 4u;
      sh[0] = h ? 8u : 24u; sh[1] = h ? 0u : 16u;
      ka[0] = q3k0(2 * h); ka[1] = q3k0(2 * h + 1);
      kb[0] = 0u;
      fsa[0] = (u32)(((n & 1) << 2) + 2 * h);
      fsa[1] = fsa[0] + 1u;
    }} else if constexpr (FAM == Q3F2 || FAM == Q3F4 || FAM == Q4F4) {{
      // Analytic Q3/Q4 plan (zero MIX_PLAN constant-table loads for t4 / t6 / fq4 / fq6).
      const int n = lane & 15, h = lane >> 4;
      off[0] = (u32)((n + 15) & 15) * 4u;
      off[1] = (u32)n * 4u;
      off[2] = (FAM == Q3F4 || FAM == Q4F4) ? (u32)(16 + 2 * n + h) * 4u : (u32)(16 + n) * 4u;
      sh[0] = h ? 8u : 24u; sh[1] = h ? 0u : 16u;
      ka[0] = q3k0(2 * h); ka[1] = q3k0(2 * h + 1);
      kb[0] = q3k1(2 * h); kb[1] = q3k1(2 * h + 1);
      fsa[0] = (FAM == Q3F4 || FAM == Q4F4) ? 0u : (u32)(4 * h);
      fsa[1] = (FAM == Q3F4 || FAM == Q4F4) ? 4u : (u32)(4 * h + 2);
    }} else if constexpr (FAM == Q3F3) {{
      // Analytic Q3 coarse + MIX_PLAN[5] fine offsets (t5 / fq5).
      const int n = lane & 15, h = lane >> 4;
      const u32* r = MIX_PLAN[5] + lane * 20;
      off[0] = (u32)((n + 15) & 15) * 4u;
      off[1] = (u32)n * 4u;
#pragma unroll
      for (int i = 2; i < 6; i++) off[i] = r[i];
      sh[0] = h ? 8u : 24u; sh[1] = h ? 0u : 16u;
      ka[0] = q3k0(2 * h); ka[1] = q3k0(2 * h + 1);
      kb[0] = q3k1(2 * h); kb[1] = q3k1(2 * h + 1);
      fsa[0] = r[12]; fsa[1] = r[13];
    }} else {{
      const int row = (FAM == SY) ? cd : CD;
      const u32* r = MIX_PLAN[row] + lane * 20;
#pragma unroll
      for (int i = 0; i < NL; i++) off[i] = r[i];
#pragma unroll
      for (int j = 0; j < 2; j++) {{
        sh[j] = r[6 + j];
        ka[j] = r[8 + j];
        if constexpr (HAS_KB) kb[j] = r[10 + j];
        if constexpr (HAS_FSA) fsa[j] = r[12 + j];
      }}
      if constexpr (!HAS_KB) kb[0] = 0u;
      if constexpr (!HAS_FSA) fsa[0] = 0u;
    }}
  }}
}};
template <int CD>
__device__ __forceinline__ void ldwm(__amdgpu_buffer_rsrc_t rs, int soff, const PlanM<CD>& P, u32 (&w)[MixC<CD>::nl]) {{
#pragma unroll
  for (int i = 0; i < MixC<CD>::nl; i++) w[i] = __builtin_amdgcn_raw_buffer_load_b32(rs, (int)P.off[i], soff, 0);
}}
__device__ __forceinline__ u32 mix_nib(u32 A) {{ return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu); }}
template <int CD>
__device__ __forceinline__ v2i fragm(const u32 (&w)[MixC<CD>::nl], const PlanM<CD>& P) {{
  constexpr int F = MixC<CD>::fam;
  v2i r;
  if constexpr (F == P8) {{
    r[0] = (int)w[0];
    r[1] = (int)w[1];
  }} else if constexpr (F == SY) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[2 * j], w[2 * j + 1], P.sh[j]);
      const u32 r1 = x * P.ka[j];
      const u32 m = r1 & 0x87878787u;
      u32 m17;
      asm volatile("v_lshl_add_u32 %0, %1, 4, %1" : "=v"(m17) : "v"(m));
      r[j] = (int)(r1 + m17);
    }}
  }} else if constexpr (F == Q2) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[2 * j], w[2 * j + 1], P.sh[j]) & 0x00FFFFFFu;
      const u32 f = (w[4] >> P.fsa[j]) & 0x03030303u;
      r[j] = (int)(mix_nib(x * P.ka[j]) + (f << 2));
    }}
  }} else if constexpr (F == Q2F0) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[2 * j], w[2 * j + 1], P.sh[j]);
      r[j] = (int)mix_nib(x * P.ka[j]);
    }}
  }} else if constexpr (F == Q3F0) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[0], w[1], P.sh[j]);
      r[j] = (int)(mix_nib(x * P.ka[j]) + ((x * P.kb[j]) & 0x0F0F0F0Fu));
    }}
  }} else if constexpr (F == Q3WF0) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[2 * j], w[2 * j + 1], P.sh[j]);
      r[j] = (int)(mix_nib(x * P.ka[j]) + ((x * P.kb[j]) & 0x0F0F0F0Fu));
    }}
  }} else if constexpr (F == Q2F1) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[0], w[1], P.sh[j]);
      const u32 f = (w[2] >> P.fsa[j]) & 0x01010101u;
      r[j] = (int)(mix_nib(x * P.ka[j]) + (f << 3));
    }}
  }} else if constexpr (F == Q3WF2) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[2 * j], w[2 * j + 1], P.sh[j]);
      const u32 c = mix_nib(x * P.ka[j]) + ((x * P.kb[j]) & 0x0F0F0F0Fu);
      const u32 f = (w[4] >> P.fsa[j]) & 0x03030303u;
      r[j] = (int)(c + (f << 2));
    }}
  }} else if constexpr (F == Q3W12F4) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[2 * j], w[2 * j + 1], P.sh[j]) & 0x00FFFFFFu;
      const u32 c = mix_nib(x * P.ka[j]) + ((x * P.kb[j]) & 0x0F0F0F0Fu);
      const u32 f = (w[4] >> P.fsa[j]) & 0x0F0F0F0Fu;
      r[j] = (int)(c * 3u + (f << 2));
    }}
  }} else if constexpr (F == Q4F4) {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[0], w[1], P.sh[j]);
      const u32 c = mix_nib(x * P.ka[j]) + mix_nib(x * P.kb[j]);
      const u32 f = (w[2] >> P.fsa[j]) & 0x0F0F0F0Fu;
      r[j] = (int)(c * 3u + (f << 2));
    }}
  }} else {{
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      const u32 x = __builtin_amdgcn_alignbit(w[0], w[1], P.sh[j]);
      const u32 c = mix_nib(x * P.ka[j]) + ((x * P.kb[j]) & 0x0F0F0F0Fu);
      if constexpr (F == Q3F2) {{
        r[j] = (int)(c + (((w[2] >> P.fsa[j]) & 0x03030303u) << 2));
      }} else if constexpr (F == Q3F4) {{
        r[j] = (int)((c << 2) + ((w[2] >> P.fsa[j]) & 0x0F0F0F0Fu) * 3u);
      }} else {{
        const int ln = (int)(threadIdx.x & 31);
        const u32* mr = MIX_PLAN[CD] + ln * 20;
        const u32 f = ((w[2 + 2 * j] >> P.fsa[j]) & mr[14 + j]) | ((w[3 + 2 * j] >> mr[16 + j]) & mr[18 + j]);
        r[j] = (int)((c << 2) + f * 7u);
      }}
    }}
  }}
  return r;
}}
// Per-record metadata (32 B at recs[slot + 2]):
//   word 2: rank | (compact ? 0x80000000 : 0) | (padded_8bpw ? 0x40000000 : 0)
//   word 3: gu idx | dn idx << 8 | rot_code << 16 | 0x5D << 24  (idx 0..6 = t2..t6, 7 = plain8)
//   words 4/5: gu/dn unit f32 bits (1.0f for plain8); words 6/7: gu/dn tile words (16..64)
template <bool GU>
__device__ __forceinline__ int mix_code(const char* meta) {{
  const u32 c = *(const u32*)(meta + 12u);
  return __builtin_amdgcn_readfirstlane((int)(GU ? (c & 0xFFu) : ((c >> 8) & 0xFFu)));
}}
template <bool GU>
__device__ __forceinline__ float mix_ku(const char* meta) {{
  const u32 u = *(const u32*)(meta + (GU ? 16u : 20u));
  return __uint_as_float((u32)__builtin_amdgcn_readfirstlane((int)u)) * (1.0f / 256.0f);
}}
template <bool GU>
__device__ __forceinline__ u32 mix_woff(const char* rec, const char* meta) {{
  if constexpr (GU) return 0u;
  return (u32)__builtin_amdgcn_readfirstlane((int)((size_t)(meta - rec) + 256u));
}}
template <bool GU, int H = 2048, int IH = 256>
__device__ __forceinline__ u32 mix_soff(const char* rec, const char* meta) {{
  if constexpr (GU) return (u32)__builtin_amdgcn_readfirstlane((int)((size_t)(meta - rec) - (size_t)(4 * IH)));
  const u32 r2 = (u32)__builtin_amdgcn_readfirstlane((int)(*(const u32*)(meta + 8u)));
  const u32 dw = (r2 & 0x80000000u)
      ? (u32)__builtin_amdgcn_readfirstlane((int)(*(const u32*)(meta + 28u)))
      : ((r2 & 0x40000000u) ? 64u : 48u);
  return (u32)__builtin_amdgcn_readfirstlane((int)((size_t)(meta - rec) + 256u + (size_t)dw * (size_t)((H / 64) * IH)));
}}
// ---- end FITQ-I2 ----

"""


def fn_span(src, name):
    i = src.index(f" void {name}(")
    t = src.rindex("\n", 0, i) + 1
    pt = src.rindex("\n", 0, t - 1) + 1
    if src.startswith("template <", pt):
        t = pt
    b = src.index(") {\n", i) + 2
    d, k = 1, b + 1
    while d:
        if src[k] == "{":
            d += 1
        elif src[k] == "}":
            d -= 1
        k += 1
    return t, b, k  # [t, k) the function; src[b] = its '{'


EPI_CALL = re.compile(r"(\b(?:t4i_epi_l|epi_l16|epi_l|epi)\([^;]*?)\);")


def mix_body(src, name):
    t, b, k = fn_span(src, name)
    fn = src[t:k]
    head, body = fn[:b - t + 1], fn[b - t + 1:-1]
    gu = "WOFF == 0u"
    pl = "  const Plan4 P(lane);\n"
    assert body.count(pl) == 1, name
    pre, suf = body.split(pl)

    # Inject `meta_` right after `rec = (const char*)recs[...]`.
    m_rec = re.search(r"  const char\* rec = \(const char\*\)recs\[([^\]]+)\];\n", pre)
    assert m_rec, f"{name}: missing rec_ln"
    idx_expr = m_rec.group(1)
    pre = (
        pre[:m_rec.end()]
        + f"  const char* meta_ = (const char*)recs[({idx_expr}) + 2];\n"
        + pre[m_rec.end():]
    )

    # Split out code-independent tail so LLVM does NOT duplicate the WMMA/reduction/epilogue loops
    # across `switch (cd_)` (WS-6: eliminates SGPR spills & cuts VGPRs to tqd4 parity).
    prefill_split = "  const __amdgpu_buffer_rsrc_t xs = RSRC(X);\n"
    decode_split = "  if constexpr (NW > 1) {\n"
    is_prefill_slab = name in ("body_pf", "t4h_pf", "t4i_dn_pf", "t4i_gu_n2")
    if is_prefill_slab:
        assert prefill_split in suf, name
        mid, tail = suf.split(prefill_split, 1)
        tail = prefill_split + tail
        hoist = ""
        for decl in ("  v2i a[KT];\n", "  const int h = lane >> 4;\n", "  const int nt = nb * 8 + wave;\n"):
            if decl in mid:
                mid = mid.replace(decl, "")
                hoist += decl
    else:
        assert decode_split in suf, name
        ws_marker = "  const __amdgpu_buffer_rsrc_t ws = "
        assert ws_marker in suf, name
        h_part, rest = suf.split(ws_marker, 1)
        hoist = h_part
        acc_re = re.compile(
            r"  v8i acc\[MT\];\n#pragma unroll\n  for \(int m = 0; m < MT; m\+\+\) acc\[m\] = \(v8i\)\{0, 0, 0, 0, 0, 0, 0, 0\};\n"
        )
        m_acc = acc_re.search(rest)
        assert m_acc, name
        hoist += m_acc.group(0)
        rest = ws_marker + rest[:m_acc.start()] + rest[m_acc.end():]
        mid, tail = rest.split(decode_split, 1)
        tail = decode_split + tail

    mid = mid.replace("rec + WOFF +", f"rec + mix_woff<{gu}>(rec, meta_) +")
    mid = mid.replace("ldw4(", "ldwm<CD>(").replace("frag4(", "fragm<CD>(")
    mid = mid.replace("[3] = {0, 0, 0}", "[MixC<CD>::nl] = {}")
    mid = mid.replace("[3]", "[MixC<CD>::nl]")
    mid = re.sub(
        r"for \(int i = 0; i < 3; i\+\+\) cw(\[d\])?\[i\] = nw",
        r"for (int i = 0; i < MixC<CD>::nl; i++) cw\1[i] = nw",
        mid,
    )
    # Chunk prefill weight decode into groups of 4 tiles instead of w[16][6] (saves ~95 VGPRs on t5).
    mid = re.sub(
        r"([ ]+)u32 w\[(KW|KT)\]\[MixC<CD>::nl\];\n#pragma unroll\n\1for \(int j = 0; j < \2; j\+\+\) ldwm<CD>\((.+?), w\[j\]\);\n#pragma unroll\n\1for \(int j = 0; j < \2; j\+\+\) ([^\n]+)fragm<CD>\(w\[j\], P\);",
        lambda m: (
            f"{m.group(1)}constexpr int CS_ = 4;\n"
            f"{m.group(1)}for (int j0_ = 0; j0_ < {m.group(2)}; j0_ += CS_) {{\n"
            f"{m.group(1)}  u32 w[CS_][MixC<CD>::nl];\n"
            f"#pragma unroll\n"
            f"{m.group(1)}  for (int jj_ = 0; jj_ < CS_; jj_++) {{ const int j = j0_ + jj_; ldwm<CD>({m.group(3)}, w[jj_]); }}\n"
            f"#pragma unroll\n"
            f"{m.group(1)}  for (int jj_ = 0; jj_ < CS_; jj_++) {{ const int j = j0_ + jj_; {m.group(4)}fragm<CD>(w[jj_], P); }}\n"
            f"{m.group(1)}}}"
        ),
        mid,
    )
    # In t4b_body, cap pipelined weight group depth D to 4 when nl > 3 (SY/Q2/t5) so cw+nw <= 48 VGPRs
    # while keeping D = 8 for t4/t6/plain8 (nl <= 3). Also switch EPI destination from fp32 `L` to bf16 `L16`.
    if name == "t4b_body":
        head = head.replace("float* __restrict__ L,", "unsigned short* __restrict__ L16,")
        mid = mid.replace(
            "  constexpr int D = 8, J = KT / NW, NG = J / D;\n",
            "  constexpr int D = (MixC<CD>::nl > 3 ? 4 : 8), J = KT / NW, NG = J / D;\n",
        )
        tail = tail.replace(
            "if constexpr (EPI) epi_l(acc[m], nt, h, tok, T4B_ROW(r0 + tok), sx, sa, srow, L);",
            "if constexpr (EPI) epi_l16(acc[m], nt, h, tok, T4B_ROW(r0 + tok), sx, sa, srow, L16);",
        )
    assert "[3]" not in mid and "i < 3;" not in mid, name
    out = []
    for ln in mid.split("\n"):
        if "ldwm<CD>(" in ln or "RSRC(" in ln:
            ln = ln.replace(" * 128", " * tb_")
        out.append(ln)
    mid = "\n".join(out)
    tail = EPI_CALL.sub(r"\1, ku_, c256_);", tail)
    # Load `ku_`, `c256_`, and `srow` AFTER `switch` from `meta_` (L1 scalar cache, zero live SGPRs across K-loop).
    epi_meta = (
        f"  const float ku_ = mix_ku<{gu}>(meta_);\n"
        f"  const long long c256_ = mix_centre(mix_code<{gu}>(meta_));\n"
        f"  const _Float16* srow = (const _Float16*)(rec + mix_soff<{gu}, ({gu} ? K : N), ({gu} ? (N / 2) : K)>(rec, meta_));\n"
    )
    srow_ln = "  const _Float16* srow = (const _Float16*)(rec + SOFF);\n"
    assert srow_ln in tail, name
    tail = tail.replace(srow_ln, epi_meta, 1)
    lam = (
        hoist
        + "  auto dec_ = [&](auto cdc_, int cd_v) {\n"
        "    constexpr int CD = decltype(cdc_)::value;\n"
        "    const int tb_ = mix_tb<CD>(cd_v);\n"
        "    const PlanM<CD> P(lane, cd_v);\n"
        + mid.rstrip()
        + "\n  };\n"
        f"  const int cd_ = mix_code<{gu}>(meta_);\n"
        "  switch (cd_) {\n"
        "    case 0: case 1: case 2: dec_(MixIC<2>{}, cd_); break;\n"
        "    case 3: dec_(MixIC<3>{}, 3); break;\n"
        "    case 4: dec_(MixIC<4>{}, 4); break;\n"
        "    case 5: dec_(MixIC<5>{}, 5); break;\n"
        "    case 6: dec_(MixIC<6>{}, 6); break;\n"
        "    case 7: dec_(MixIC<7>{}, 7); break;\n"
        "    case 8: dec_(MixIC<8>{}, 8); break;\n"
        "    case 9: dec_(MixIC<9>{}, 9); break;\n"
        "    case 10: dec_(MixIC<10>{}, 10); break;\n"
        "    case 11: dec_(MixIC<11>{}, 11); break;\n"
        "    case 12: dec_(MixIC<12>{}, 12); break;\n"
        "    case 13: dec_(MixIC<13>{}, 13); break;\n"
        "    case 14: dec_(MixIC<14>{}, 14); break;\n"
        "    default: __builtin_trap();\n"
        "  }\n"
        + tail
    )
    return src[:t] + head + pre + lam + "}" + src[k:]


def mix_epi_def(src, name):
    t, b, k = fn_span(src, name)
    fn = src[t:k]
    sig_end = b - t - 2  # ')' before ' {'
    assert fn[sig_end] == ")", name
    fn = fn[:sig_end] + ", const float ku_, const long long c256_" + fn[sig_end:]
    fn = fn.replace("C256", "c256_").replace("KUNIT", "ku_")
    if name == "epi_l":
        fn = (
            "__device__ __forceinline__ void epi_l16(const v8i& acc, int nt, int h, int rr, int xrow, const float* __restrict__ sx,\n"
            "                                        const int* __restrict__ sa, const _Float16* __restrict__ srow,\n"
            "                                        unsigned short* __restrict__ L16, const float ku_, const long long c256_) {\n"
            "  const float s = sx[xrow];\n"
            "  const long long z = c256_ * (long long)sa[xrow];\n"
            "  const uint4 sr_pk = *reinterpret_cast<const uint4*>(srow + 16 * nt + 8 * h);\n"
            "  const u32 sr_w[4] = {sr_pk.x, sr_pk.y, sr_pk.z, sr_pk.w};\n"
            "  u32 pk[4];\n"
            "#pragma unroll\n"
            "  for (int i = 0; i < 4; i++) {\n"
            "    union { u32 u; _Float16 h[2]; } sh = {sr_w[i]};\n"
            "    float v0 = (float)(256ll * (long long)acc[2 * i] - z);\n"
            "    v0 = v0 * s; v0 = v0 * ku_; v0 = v0 * (float)sh.h[0];\n"
            "    float v1 = (float)(256ll * (long long)acc[2 * i + 1] - z);\n"
            "    v1 = v1 * s; v1 = v1 * ku_; v1 = v1 * (float)sh.h[1];\n"
            "    pk[i] = (u32)bf16_rne(v0) | ((u32)bf16_rne(v1) << 16);\n"
            "  }\n"
            "  *reinterpret_cast<uint4*>(L16 + rr * 136 + ((16 * nt + 8 * h) & 127)) = make_uint4(pk[0], pk[1], pk[2], pk[3]);\n"
            "}"
        )
    elif name == "t4i_epi_l":
        fn = (
            "static __device__ __forceinline__ void t4i_epi_l(const v8i& acc, int nt, int h, int rr, int xrow,\n"
            "                                                 const float* __restrict__ sx, const int* __restrict__ sa,\n"
            "                                                 const _Float16* __restrict__ srow, float* __restrict__ L, const float ku_, const long long c256_) {\n"
            "#pragma clang fp contract(off)\n"
            "  const float s = sx[xrow];\n"
            "  const long long z = c256_ * (long long)sa[xrow];\n"
            "  const uint4 sr_pk = *reinterpret_cast<const uint4*>(srow + 16 * nt + 8 * h);\n"
            "  const u32 sr_w[4] = {sr_pk.x, sr_pk.y, sr_pk.z, sr_pk.w};\n"
            "  float o[8];\n"
            "#pragma unroll\n"
            "  for (int i = 0; i < 4; i++) {\n"
            "    union { u32 u; _Float16 h[2]; } sh = {sr_w[i]};\n"
            "    float v0 = (float)(256ll * (long long)acc[2 * i] - z);\n"
            "    v0 = v0 * s; v0 = v0 * ku_; v0 = v0 * (float)sh.h[0];\n"
            "    o[2 * i] = bf16f(bf16_rne(v0));\n"
            "    float v1 = (float)(256ll * (long long)acc[2 * i + 1] - z);\n"
            "    v1 = v1 * s; v1 = v1 * ku_; v1 = v1 * (float)sh.h[1];\n"
            "    o[2 * i + 1] = bf16f(bf16_rne(v1));\n"
            "  }\n"
            "  float4* d = reinterpret_cast<float4*>(L + rr * T4I_LS + ((16 * nt + 8 * h) & 127));\n"
            "  d[0] = make_float4(o[0], o[1], o[2], o[3]);\n"
            "  d[1] = make_float4(o[4], o[5], o[6], o[7]);\n"
            "}"
        )
    return src[:t] + fn + src[k:]


FRONT_I512 = r'''// TP=1 (IH=512: N_gu=1024, K_dn=512) routed-expert variants (leaves all TP=2 symbols untouched).
extern "C" __global__ __launch_bounds__(128) void tqd4_gu_m16_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body<1024, 2048, 0u, 0u, 4, 1>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_gu_m16_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body<1024, 2048, 0u, 0u, 8, 1>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_gu_m32_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body<1024, 2048, 0u, 0u, 4, 2>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_gu_m32_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body<1024, 2048, 0u, 0u, 8, 2>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_gu_pf_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body_pf<1024, 2048, 0u, 0u, 4>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_gu_pf_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body_pf<1024, 2048, 0u, 0u, 8>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_dn_m16_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body<2048, 512, 1u, 0u, 4, 1>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_dn_m16_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body<2048, 512, 1u, 0u, 8, 1>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_dn_m32_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body<2048, 512, 1u, 0u, 4, 2>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_dn_m32_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body<2048, 512, 1u, 0u, 8, 2>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(128) void tqd4_dn_pf_nw4_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body_pf<2048, 512, 1u, 0u, 4>(recs, tab, rows, X, sx, sa, Y);
}
extern "C" __global__ __launch_bounds__(256) void tqd4_dn_pf_nw8_i512(const unsigned long long* __restrict__ recs, const int* __restrict__ tab, const int* __restrict__ rows, const signed char* __restrict__ X, const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  body_pf<2048, 512, 1u, 0u, 8>(recs, tab, rows, X, sx, sa, Y);
}
'''

SILU_I512_HELPER = r'''
// TP=1 (IH = 512) routed down input a route row, one wave: supports rot_code 0 (256), 1 (128), 2 (512).
static __device__ __forceinline__ void t4b_silu_row_wave_i512(
    const int r, const unsigned short* __restrict__ G, const u32* __restrict__ sig,
    signed char* __restrict__ Q, float* __restrict__ sc, int* __restrict__ sa, const int rot_code) {
#pragma clang fp contract(off)
  const int lane = threadIdx.x & 31;
  const int b0 = (8 * lane) & 31;
  float w[2][8];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint4 rg = *reinterpret_cast<const uint4*>(G + (size_t)r * 1024 + 256 * c + 8 * lane);
    const uint4 ru = *reinterpret_cast<const uint4*>(G + (size_t)r * 1024 + 512 + 256 * c + 8 * lane);
    const u32 wg[4] = {rg.x, rg.y, rg.z, rg.w}, wu[4] = {ru.x, ru.y, ru.z, ru.w};
    float g[8], u[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      g[j] = bf16f((unsigned short)((j & 1) ? (wg[j >> 1] >> 16) : (wg[j >> 1] & 0xFFFFu)));
      u[j] = bf16f((unsigned short)((j & 1) ? (wu[j >> 1] >> 16) : (wu[j >> 1] & 0xFFFFu)));
    }
    t4b_bfly8(g);
    t4b_bfly8(u);
#pragma unroll
    for (int m = 1; m < 16; m <<= 1)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        g[j] = t4b_bfly(g[j], lane, m);
        u[j] = t4b_bfly(u[j], lane, m);
      }
    const u32 sg_g = sig[(256 * c + 8 * lane) >> 5];
    const u32 sg_u = sig[(512 + 256 * c + 8 * lane) >> 5];
    const u32 sg_d = sig[96 + ((256 * c + 8 * lane) >> 5)];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float gv = ((sg_g >> (b0 + j)) & 1u) ? -(g[j] * INV128) : (g[j] * INV128);
      const float uv = ((sg_u >> (b0 + j)) & 1u) ? -(u[j] * INV128) : (u[j] * INV128);
      const float p = (gv * __builtin_amdgcn_rcpf(1.f + __expf(-gv))) * uv;
      w[c][j] = ((sg_d >> (b0 + j)) & 1u) ? -p : p;
    }
    t4b_bfly8(w[c]);
#pragma unroll
    for (int m = 1; m < 16; m <<= 1)
#pragma unroll
      for (int j = 0; j < 8; ++j) w[c][j] = t4b_bfly(w[c][j], lane, m);
    if (rot_code != 1) {
#pragma unroll
      for (int j = 0; j < 8; ++j) w[c][j] = t4b_bfly(w[c][j], lane, 16);
    }
  }
  if (rot_code == 2) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float a = w[0][j], b = w[1][j];
      w[0][j] = a + b;
      w[1][j] = a - b;
    }
  }
  const float inv_rot = (rot_code == 1) ? INV128 : ((rot_code == 2) ? (INV128 * 0.5f) : 0.0625f);
  float am = 0.f;
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      w[c][j] = w[c][j] * inv_rot;
      am = fmaxf(am, fabsf(w[c][j]));
    }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  const float scl = fmaxf(am * (1.f / 127.f), 1e-30f);
  const float inv_scl = am > 0.f ? __fdiv_rn(127.f, am) : 1.f;
  int sum = 0;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    u32 lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int q = (int)fminf(fmaxf(rintf(w[c][j] * inv_scl), -127.f), 127.f);
      sum += q;
      if (j < 4) lo |= ((u32)q & 0xFFu) << (8 * j); else hi |= ((u32)q & 0xFFu) << (8 * (j - 4));
    }
    *reinterpret_cast<uint2*>(Q + (size_t)r * 512 + 256 * c + 8 * lane) = make_uint2(lo, hi);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
  if (lane == 0) {
    sc[r] = scl;
    sa[r] = sum;
  }
}
'''

SILU_W8_I512_KERNEL = r'''
extern "C" __global__ __launch_bounds__(256) void tqd4_silu_w8_t256_i512(
    const unsigned short* __restrict__ G, const unsigned long long* __restrict__ xdn, const int* __restrict__ te,
    const int* __restrict__ t0, const int* __restrict__ tr, const int* __restrict__ meta, signed char* __restrict__ Q,
    float* __restrict__ sc, int* __restrict__ sa, int rot_code, int e_shared) {
  const int tile = blockIdx.x;
  if (tile >= meta[0]) return;
  const int e = te[tile];
  if (e == e_shared) return;
  const int row0 = t0[tile], M = tr[tile];
  const u32* __restrict__ sig = (const u32*)(uintptr_t)xdn[3 * (size_t)e + 2];
  for (int m = threadIdx.x >> 5; m < M; m += 8) t4b_silu_row_wave_i512(row0 + m, G, sig, Q, sc, sa, rot_code);
}
'''

BACK_FAST_PREFILL = r'''// 4-wave (128-thread), 2-N-tile/wave, unioned 8,704 B LDS (4 WGs/CU) generic-by-code {t2..t6, plain8}
// prefill down + folded Hadamard-128 epilogue: matches tqd46_back's speed tier for mixed-bitrate FITQ.
static __device__ __forceinline__ void t4i_epi_l16_srow_mix(
    const v8i& acc, const int nt, const int h, const int lrow,
    const float s, const long long z, const uint4 sr_pk,
    unsigned short* __restrict__ L16, const float ku_) {
#pragma clang fp contract(off)
  const u32 sr_w[4] = {sr_pk.x, sr_pk.y, sr_pk.z, sr_pk.w};
  u32 pk[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    union { u32 u; _Float16 h[2]; } sh = {sr_w[i]};
    float v0 = (float)(256ll * (long long)acc[2 * i] - z);
    v0 = v0 * s; v0 = v0 * ku_; v0 = v0 * (float)sh.h[0];
    float v1 = (float)(256ll * (long long)acc[2 * i + 1] - z);
    v1 = v1 * s; v1 = v1 * ku_; v1 = v1 * (float)sh.h[1];
    pk[i] = (u32)bf16_rne(v0) | ((u32)bf16_rne(v1) << 16);
  }
  *reinterpret_cast<uint4*>(L16 + lrow * T4I_LS + ((16 * nt + 8 * h) & 127)) =
      make_uint4(pk[0], pk[1], pk[2], pk[3]);
}

template <int NW>
static __device__ __forceinline__ void t4i_epi_rows16_hw16_mix(
    unsigned short* __restrict__ Y, const u32 sig8,
    const int row0, const int M, const int nb, const unsigned short* __restrict__ s) {
#pragma clang fp contract(off)
  const int tid = threadIdx.x, hw_id = tid >> 4, hl = tid & 15;
  const int n0 = nb * 128 + 8 * hl;
  u32 sb[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) sb[j] = ((sig8 >> j) & 1u) ? 0x80000000u : 0u;
  for (int m = hw_id; m < M; m += 2 * NW) {
    const uint4 r4 = *reinterpret_cast<const uint4*>(s + m * T4I_LS + 8 * hl);
    const u32 rw[4] = {r4.x, r4.y, r4.z, r4.w};
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[2 * j] = bf16f((unsigned short)(rw[j] & 0xFFFFu));
      v[2 * j + 1] = bf16f((unsigned short)(rw[j] >> 16));
    }
    t4b_bfly8(v);
#pragma unroll
    for (int k = 1; k < 16; k <<= 1)
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = t4b_bfly(v[j], hl, k);
    u32 w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float y0 = __uint_as_float(__float_as_uint(v[2 * j] * INV128) ^ sb[2 * j]);
      const float y1 = __uint_as_float(__float_as_uint(v[2 * j + 1] * INV128) ^ sb[2 * j + 1]);
      w[j] = (u32)bf16_rne(y0) | ((u32)bf16_rne(y1) << 16);
    }
    *reinterpret_cast<uint4*>(Y + (size_t)(row0 + m) * 2048 + n0) = make_uint4(w[0], w[1], w[2], w[3]);
  }
}

extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(8, 12))) void tqd4i_dn_pf_epi_w4n2(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab,
    const int* __restrict__ rows, const signed char* __restrict__ X,
    const float* __restrict__ sx, const int* __restrict__ sa,
    unsigned short* __restrict__ Y, const unsigned long long* __restrict__ xdn) {
  constexpr int K = 256, KT = 16, SX_STR = K + 16;
  __shared__ __attribute__((aligned(16))) union {
    unsigned short L16[32 * T4I_LS];
    signed char sX[32 * 272];
  } sh;
  const int nb = blockIdx.x, item = blockIdx.y;
  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt == 0) return;
  const int tid = threadIdx.x, lane = tid & 31, h = lane >> 4;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int ntt = (cnt + 15) >> 4;
  const int lr = tid >> 4, lc = (tid & 15) * 16;
  const int lrow0 = lane & 15, lrow1 = 16 + lrow0;

  // Overlap initial sX (tb = 0) global gather with weight loads & decode.
  {
    const bool has1_0 = 1 < ntt;
    for (int rbase = 0; rbase < (has1_0 ? 32 : 16); rbase += 8) {
      const int tok_l = rbase + lr;
      const int src_r = tok_l < cnt ? rows[r0 + tok_l] : 0;
      *(uint4*)(sh.sX + (rbase + lr) * SX_STR + lc) = *(const uint4*)(X + (size_t)src_r * K + lc);
    }
  }

  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* rec = (const char*)recs[us];
  const char* meta_ = (const char*)recs[us + 2];
  const u32 woff_ = mix_woff<false>(rec, meta_);
  const int nt0 = nb * 8 + wave * 2, nt1 = nt0 + 1;
  v2i a0[KT], a1[KT];
  const int cd = mix_code<false>(meta_);
  auto dec_ = [&](auto cdc_, int cd_v) {
    constexpr int CD = decltype(cdc_)::value;
    const int tb_ = mix_tb<CD>(cd_v);
    const PlanM<CD> P(lane, cd_v);
    const __amdgpu_buffer_rsrc_t ws0 = RSRC(t4b_uni(rec + woff_ + (size_t)nt0 * KT * tb_));
    const __amdgpu_buffer_rsrc_t ws1 = RSRC(t4b_uni(rec + woff_ + (size_t)nt1 * KT * tb_));
    constexpr int CS_ = (MixC<CD>::nl > 3 ? 2 : 4);
    for (int j0_ = 0; j0_ < KT; j0_ += CS_) {
      u32 w[CS_][MixC<CD>::nl];
#pragma unroll
      for (int jj_ = 0; jj_ < CS_; jj_++) ldwm<CD>(ws0, (j0_ + jj_) * tb_, P, w[jj_]);
#pragma unroll
      for (int jj_ = 0; jj_ < CS_; jj_++) a0[j0_ + jj_] = fragm<CD>(w[jj_], P);
    }
    for (int j0_ = 0; j0_ < KT; j0_ += CS_) {
      u32 w[CS_][MixC<CD>::nl];
#pragma unroll
      for (int jj_ = 0; jj_ < CS_; jj_++) ldwm<CD>(ws1, (j0_ + jj_) * tb_, P, w[jj_]);
#pragma unroll
      for (int jj_ = 0; jj_ < CS_; jj_++) a1[j0_ + jj_] = fragm<CD>(w[jj_], P);
    }
  };
  switch (cd) {
    case 0: case 1: case 2: dec_(MixIC<2>{}, cd); break;
    case 3: dec_(MixIC<3>{}, 3); break;
    case 4: dec_(MixIC<4>{}, 4); break;
    case 5: dec_(MixIC<5>{}, 5); break;
    case 6: dec_(MixIC<6>{}, 6); break;
    case 7: dec_(MixIC<7>{}, 7); break;
    case 8: dec_(MixIC<8>{}, 8); break;
    case 9: dec_(MixIC<9>{}, 9); break;
    case 10: dec_(MixIC<10>{}, 10); break;
    case 11: dec_(MixIC<11>{}, 11); break;
    case 12: dec_(MixIC<12>{}, 12); break;
    case 13: dec_(MixIC<13>{}, 13); break;
    case 14: dec_(MixIC<14>{}, 14); break;
    default: __builtin_trap();
  }
  const float ku_ = mix_ku<false>(meta_);
  const long long c256_ = mix_centre(cd);
  const _Float16* srow = (const _Float16*)(rec + mix_soff<false, 2048, 256>(rec, meta_));
  const uint4 sr0 = *reinterpret_cast<const uint4*>(srow + 16 * nt0 + 8 * h);
  const uint4 sr1 = *reinterpret_cast<const uint4*>(srow + 16 * nt1 + 8 * h);
  const u32* __restrict__ sig = (const u32*)(uintptr_t)xdn[us + 2] + 32;
  const int n0_sig = nb * 128 + 8 * (tid & 15);
  const u32 sig8 = (sig[n0_sig >> 5] >> (n0_sig & 31)) & 0xFFu;

  for (int tb = 0; tb < ntt; tb += 2) {
    const bool has1 = (tb + 1) < ntt;
    if (tb > 0) {
      for (int rbase = 0; rbase < (has1 ? 32 : 16); rbase += 8) {
        const int tok_l = 16 * tb + rbase + lr;
        const int src_r = tok_l < cnt ? rows[r0 + tok_l] : 0;
        *(uint4*)(sh.sX + (rbase + lr) * SX_STR + lc) = *(const uint4*)(X + (size_t)src_r * K + lc);
      }
    }
    m3_bar();
    const signed char* px0 = sh.sX + lrow0 * SX_STR + 8 * h;
    v8i acc00 = {0, 0, 0, 0, 0, 0, 0, 0}, acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    if (has1) {
      const signed char* px1 = sh.sX + lrow1 * SX_STR + 8 * h;
      v8i acc10 = {0, 0, 0, 0, 0, 0, 0, 0}, acc11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int j = 0; j < KT; j++) {
        const v2i x0 = *(const v2i*)(px0 + 16 * j);
        const v2i x1 = *(const v2i*)(px1 + 16 * j);
        acc00 = mmaq(a0[j], x0, acc00);
        acc01 = mmaq(a1[j], x0, acc01);
        acc10 = mmaq(a0[j], x1, acc10);
        acc11 = mmaq(a1[j], x1, acc11);
      }
      m3_bar();
      const int tok0 = 16 * tb + lrow0, tok1 = 16 * tb + lrow1;
      if (tok0 < cnt) {
        const int xrow0 = rows[r0 + tok0];
        const float s0 = sx[xrow0];
        const long long z0 = c256_ * (long long)sa[xrow0];
        t4i_epi_l16_srow_mix(acc00, nt0, h, lrow0, s0, z0, sr0, sh.L16, ku_);
        t4i_epi_l16_srow_mix(acc01, nt1, h, lrow0, s0, z0, sr1, sh.L16, ku_);
      }
      if (tok1 < cnt) {
        const int xrow1 = rows[r0 + tok1];
        const float s1 = sx[xrow1];
        const long long z1 = c256_ * (long long)sa[xrow1];
        t4i_epi_l16_srow_mix(acc10, nt0, h, lrow1, s1, z1, sr0, sh.L16, ku_);
        t4i_epi_l16_srow_mix(acc11, nt1, h, lrow1, s1, z1, sr1, sh.L16, ku_);
      }
    } else {
#pragma unroll
      for (int j = 0; j < KT; j++) {
        const v2i x0 = *(const v2i*)(px0 + 16 * j);
        acc00 = mmaq(a0[j], x0, acc00);
        acc01 = mmaq(a1[j], x0, acc01);
      }
      m3_bar();
      const int tok0 = 16 * tb + lrow0;
      if (tok0 < cnt) {
        const int xrow0 = rows[r0 + tok0];
        const float s0 = sx[xrow0];
        const long long z0 = c256_ * (long long)sa[xrow0];
        t4i_epi_l16_srow_mix(acc00, nt0, h, lrow0, s0, z0, sr0, sh.L16, ku_);
        t4i_epi_l16_srow_mix(acc01, nt1, h, lrow0, s0, z0, sr1, sh.L16, ku_);
      }
    }
    m3_bar();
    const int mr = cnt - 16 * tb < 32 ? cnt - 16 * tb : 32;
    t4i_epi_rows16_hw16_mix<4>(Y, sig8, r0 + 16 * tb, mr, nb, sh.L16);
    if (tb + 2 < ntt) m3_bar();
  }
}

// TP=1 (K = 512, KT = 32) generic-by-code {t2..t6, plain8} prefill down + folded Hadamard-128 epilogue:
// 2 K-halves of 256 (each split into 2 x 8-tile sub-chunks) through the same 8,704 B unioned LDS (4 WGs/CU).
extern "C" __global__ __launch_bounds__(128) void tqd4i_dn_pf_epi_w4n2_i512(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab,
    const int* __restrict__ rows, const signed char* __restrict__ X,
    const float* __restrict__ sx, const int* __restrict__ sa,
    unsigned short* __restrict__ Y, const unsigned long long* __restrict__ xdn) {
  constexpr int K = 512, KH = 256, KT = 32, KTH = 16, BK = 8, SX_STR = KH + 16;
  __shared__ __attribute__((aligned(16))) union {
    unsigned short L16[32 * T4I_LS];
    signed char sX[32 * 272];
  } sh;
  const int nb = blockIdx.x, item = blockIdx.y;
  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt == 0) return;
  const int tid = threadIdx.x, lane = tid & 31, h = lane >> 4;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int ntt = (cnt + 15) >> 4;
  const int lr = tid >> 4, lc = (tid & 15) * 16;
  const int lrow0 = lane & 15, lrow1 = 16 + lrow0;

  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* rec = (const char*)recs[us];
  const char* meta_ = (const char*)recs[us + 2];
  const u32 woff_ = mix_woff<false>(rec, meta_);
  const int nt0 = nb * 8 + wave * 2, nt1 = nt0 + 1;
  const int cd = mix_code<false>(meta_);
  const float ku_ = mix_ku<false>(meta_);
  const long long c256_ = mix_centre(cd);
  const _Float16* srow = (const _Float16*)(rec + mix_soff<false, 2048, 512>(rec, meta_));
  const uint4 sr0 = *reinterpret_cast<const uint4*>(srow + 16 * nt0 + 8 * h);
  const uint4 sr1 = *reinterpret_cast<const uint4*>(srow + 16 * nt1 + 8 * h);
  const u32* __restrict__ sig = (const u32*)(uintptr_t)xdn[us + 2] + 32;
  const int n0_sig = nb * 128 + 8 * (tid & 15);
  const u32 sig8 = (sig[n0_sig >> 5] >> (n0_sig & 31)) & 0xFFu;

  for (int tb = 0; tb < ntt; tb += 2) {
    const bool has1 = (tb + 1) < ntt;
    v8i acc00 = {0, 0, 0, 0, 0, 0, 0, 0}, acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8i acc10 = {0, 0, 0, 0, 0, 0, 0, 0}, acc11 = {0, 0, 0, 0, 0, 0, 0, 0};
    auto run_halves = [&](auto cdc_, int cd_v) {
      constexpr int CD = decltype(cdc_)::value;
      const int tb_ = mix_tb<CD>(cd_v);
      const PlanM<CD> P(lane, cd_v);
      const __amdgpu_buffer_rsrc_t ws0 = RSRC(t4b_uni(rec + woff_ + (size_t)nt0 * KT * tb_));
      const __amdgpu_buffer_rsrc_t ws1 = RSRC(t4b_uni(rec + woff_ + (size_t)nt1 * KT * tb_));
      for (int kh = 0; kh < 2; ++kh) {
        const int k_off = kh * KH;
        for (int rbase = 0; rbase < (has1 ? 32 : 16); rbase += 8) {
          const int tok_l = 16 * tb + rbase + lr;
          const int src_r = tok_l < cnt ? rows[r0 + tok_l] : 0;
          *(uint4*)(sh.sX + (rbase + lr) * SX_STR + lc) = *(const uint4*)(X + (size_t)src_r * K + k_off + lc);
        }
        for (int sub = 0; sub < 2; ++sub) {
          const int k0_tile = kh * KTH + sub * BK;
          v2i a0[BK], a1[BK];
          constexpr int CS_ = 4;
          for (int j0_ = 0; j0_ < BK; j0_ += CS_) {
            u32 w[CS_][MixC<CD>::nl];
#pragma unroll
            for (int jj_ = 0; jj_ < CS_; jj_++) ldwm<CD>(ws0, (k0_tile + j0_ + jj_) * tb_, P, w[jj_]);
#pragma unroll
            for (int jj_ = 0; jj_ < CS_; jj_++) a0[j0_ + jj_] = fragm<CD>(w[jj_], P);
          }
          for (int j0_ = 0; j0_ < BK; j0_ += CS_) {
            u32 w[CS_][MixC<CD>::nl];
#pragma unroll
            for (int jj_ = 0; jj_ < CS_; jj_++) ldwm<CD>(ws1, (k0_tile + j0_ + jj_) * tb_, P, w[jj_]);
#pragma unroll
            for (int jj_ = 0; jj_ < CS_; jj_++) a1[j0_ + jj_] = fragm<CD>(w[jj_], P);
          }
          if (sub == 0) m3_bar();
          const signed char* px0 = sh.sX + lrow0 * SX_STR + sub * (BK * 16) + 8 * h;
          if (has1) {
            const signed char* px1 = sh.sX + lrow1 * SX_STR + sub * (BK * 16) + 8 * h;
#pragma unroll
            for (int j = 0; j < BK; ++j) {
              const v2i x0 = *(const v2i*)(px0 + 16 * j);
              const v2i x1 = *(const v2i*)(px1 + 16 * j);
              acc00 = mmaq(a0[j], x0, acc00);
              acc01 = mmaq(a1[j], x0, acc01);
              acc10 = mmaq(a0[j], x1, acc10);
              acc11 = mmaq(a1[j], x1, acc11);
            }
          } else {
#pragma unroll
            for (int j = 0; j < BK; ++j) {
              const v2i x0 = *(const v2i*)(px0 + 16 * j);
              acc00 = mmaq(a0[j], x0, acc00);
              acc01 = mmaq(a1[j], x0, acc01);
            }
          }
        }
        m3_bar();
      }
    };
    switch (cd) {
      case 0: case 1: case 2: run_halves(MixIC<2>{}, cd); break;
      case 3: run_halves(MixIC<3>{}, 3); break;
      case 4: run_halves(MixIC<4>{}, 4); break;
      case 5: run_halves(MixIC<5>{}, 5); break;
      case 6: run_halves(MixIC<6>{}, 6); break;
      case 7: run_halves(MixIC<7>{}, 7); break;
      case 8: run_halves(MixIC<8>{}, 8); break;
      case 9: run_halves(MixIC<9>{}, 9); break;
      case 10: run_halves(MixIC<10>{}, 10); break;
      case 11: run_halves(MixIC<11>{}, 11); break;
      case 12: run_halves(MixIC<12>{}, 12); break;
      case 13: run_halves(MixIC<13>{}, 13); break;
      case 14: run_halves(MixIC<14>{}, 14); break;
      default: __builtin_trap();
    }
    const int tok0 = 16 * tb + lrow0;
    if (tok0 < cnt) {
      const int xrow0 = rows[r0 + tok0];
      const float s0 = sx[xrow0];
      const long long z0 = c256_ * (long long)sa[xrow0];
      t4i_epi_l16_srow_mix(acc00, nt0, h, lrow0, s0, z0, sr0, sh.L16, ku_);
      t4i_epi_l16_srow_mix(acc01, nt1, h, lrow0, s0, z0, sr1, sh.L16, ku_);
    }
    if (has1) {
      const int tok1 = 16 * tb + lrow1;
      if (tok1 < cnt) {
        const int xrow1 = rows[r0 + tok1];
        const float s1 = sx[xrow1];
        const long long z1 = c256_ * (long long)sa[xrow1];
        t4i_epi_l16_srow_mix(acc10, nt0, h, lrow1, s1, z1, sr0, sh.L16, ku_);
        t4i_epi_l16_srow_mix(acc11, nt1, h, lrow1, s1, z1, sr1, sh.L16, ku_);
      }
    }
    m3_bar();
    const int mr = cnt - 16 * tb < 32 ? cnt - 16 * tb : 32;
    t4i_epi_rows16_hw16_mix<4>(Y, sig8, r0 + 16 * tb, mr, nb, sh.L16);
    if (tb + 2 < ntt) m3_bar();
  }
}

// 4-n-tile/WG (64 cols/WG) double-buffered BK=8 generic-by-code {t2..t6, plain8} prefill MoE
// gate_up: 16,384 B LDS (4 WGs/CU vs 1 WG/CU in tqd4i_gu_pf_n2_g8!), 2-M-tile weight reuse, uint4 stores.
template <int CD, int N = 512>
static __device__ __forceinline__ void t4i_gu_db8_n4_mix_impl(
    const char* rec, const char* meta_, int cd_v, int np, int cnt, int r0,
    const int* __restrict__ rows, const signed char* __restrict__ X,
    const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y,
    v2i (&slab)[2][4][8 * 32]) {
  constexpr int K = 2048, KT = 128, BK = 8, NCH = KT / BK;
  const int tb = mix_tb<CD>(cd_v);
  constexpr int NL = MixC<CD>::nl;
  constexpr long long c256_ = (long long)MixC<CD>::c256;
  const int lane = threadIdx.x & 31, h = lane >> 4;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const PlanM<CD> P(lane, cd_v);
  const __amdgpu_buffer_rsrc_t ws0 = RSRC(t4b_uni(rec + (size_t)(4 * np + 0) * KT * tb));
  const __amdgpu_buffer_rsrc_t ws1 = RSRC(t4b_uni(rec + (size_t)(4 * np + 1) * KT * tb));
  const __amdgpu_buffer_rsrc_t ws2 = RSRC(t4b_uni(rec + (size_t)(4 * np + 2) * KT * tb));
  const __amdgpu_buffer_rsrc_t ws3 = RSRC(t4b_uni(rec + (size_t)(4 * np + 3) * KT * tb));
  const __amdgpu_buffer_rsrc_t xs = RSRC(X);
  const float ku_ = mix_ku<true>(meta_);
  const _Float16* srow = (const _Float16*)(rec + mix_soff<true, K, N / 2>(rec, meta_));
  const int ntt = (cnt + 15) >> 4;

  auto epi_vec = [&](const v8i& acc, int nt, int rr, float s, long long z) {
    const uint4 sr_pk = *reinterpret_cast<const uint4*>(srow + 16 * nt + 8 * h);
    const u32 sr_w[4] = {sr_pk.x, sr_pk.y, sr_pk.z, sr_pk.w};
    u32 pk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      union { u32 u; _Float16 h[2]; } sh = {sr_w[i]};
      float v0 = (float)(256ll * (long long)acc[2 * i] - z);
      v0 = v0 * s; v0 = v0 * ku_; v0 = v0 * (float)sh.h[0];
      float v1 = (float)(256ll * (long long)acc[2 * i + 1] - z);
      v1 = v1 * s; v1 = v1 * ku_; v1 = v1 * (float)sh.h[1];
      pk[i] = (u32)bf16_rne(v0) | ((u32)bf16_rne(v1) << 16);
    }
    *reinterpret_cast<uint4*>(Y + (size_t)rr * N + 16 * nt + 8 * h) =
        make_uint4(pk[0], pk[1], pk[2], pk[3]);
  };

  if (ntt <= 4) {
    constexpr int BKH = 4, NCHH = 64 / BKH;
    const int t0 = wave & 3, kh = wave >> 2;
    const int tok = 16 * t0 + (lane & 15);
    const bool live = tok < cnt;
    const int xoff = (live ? rows[r0 + tok] : 0) * K + 8 * h;
    v8i a0 = {}, a1 = {}, a2 = {}, a3 = {};
    u32 cw[4][NL], nw[4][NL];
    const int kw_off = kh * 64;
    ldwm<CD>(ws0, (kw_off + t0) * tb, P, cw[0]);
    ldwm<CD>(ws1, (kw_off + t0) * tb, P, cw[1]);
    ldwm<CD>(ws2, (kw_off + t0) * tb, P, cw[2]);
    ldwm<CD>(ws3, (kw_off + t0) * tb, P, cw[3]);
#pragma unroll
    for (int q = 0; q < 4; ++q)
      slab[0][q][(kh * 4 + t0) * 32 + lane] = fragm<CD>(cw[q], P);
    m3_bar();
    for (int ch = 0; ch < NCHH; ++ch) {
      const int buf = ch & 1;
      const int kbase = kw_off + ch * BKH;
      v2i xv[BKH];
      if (t0 < ntt) {
#pragma unroll
        for (int j = 0; j < BKH; ++j)
          xv[j] = __builtin_bit_cast(v2i, __builtin_amdgcn_raw_buffer_load_b64(xs, xoff, 16 * (kbase + j), 0));
      }
      if (ch + 1 < NCHH) {
        const int nk = kw_off + (ch + 1) * BKH + t0;
        ldwm<CD>(ws0, nk * tb, P, nw[0]);
        ldwm<CD>(ws1, nk * tb, P, nw[1]);
        ldwm<CD>(ws2, nk * tb, P, nw[2]);
        ldwm<CD>(ws3, nk * tb, P, nw[3]);
      }
      if (t0 < ntt) {
#pragma unroll
        for (int j = 0; j < BKH; ++j) {
          a0 = mmaq(slab[buf][0][(kh * 4 + j) * 32 + lane], xv[j], a0);
          a1 = mmaq(slab[buf][1][(kh * 4 + j) * 32 + lane], xv[j], a1);
          a2 = mmaq(slab[buf][2][(kh * 4 + j) * 32 + lane], xv[j], a2);
          a3 = mmaq(slab[buf][3][(kh * 4 + j) * 32 + lane], xv[j], a3);
        }
      }
      if (ch + 1 < NCHH) {
        const int nbuf = buf ^ 1;
#pragma unroll
        for (int q = 0; q < 4; ++q)
          slab[nbuf][q][(kh * 4 + t0) * 32 + lane] = fragm<CD>(nw[q], P);
        m3_bar();
      }
    }
    m3_bar();
    int* red = reinterpret_cast<int*>(slab);
    if (kh && t0 < ntt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        red[((t0 * 4 + 0) * 8 + i) * 32 + lane] = a0[i];
        red[((t0 * 4 + 1) * 8 + i) * 32 + lane] = a1[i];
        red[((t0 * 4 + 2) * 8 + i) * 32 + lane] = a2[i];
        red[((t0 * 4 + 3) * 8 + i) * 32 + lane] = a3[i];
      }
    }
    m3_bar();
    if (!kh && t0 < ntt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a0[i] += red[((t0 * 4 + 0) * 8 + i) * 32 + lane];
        a1[i] += red[((t0 * 4 + 1) * 8 + i) * 32 + lane];
        a2[i] += red[((t0 * 4 + 2) * 8 + i) * 32 + lane];
        a3[i] += red[((t0 * 4 + 3) * 8 + i) * 32 + lane];
      }
      if (live) {
        const int xr = rows[r0 + tok];
        const float s = sx[xr];
        const long long z = c256_ * (long long)sa[xr];
        epi_vec(a0, 4 * np + 0, r0 + tok, s, z);
        epi_vec(a1, 4 * np + 1, r0 + tok, s, z);
        epi_vec(a2, 4 * np + 2, r0 + tok, s, z);
        epi_vec(a3, 4 * np + 3, r0 + tok, s, z);
      }
    }
    return;
  }

  for (int tb0 = 0; tb0 < ntt; tb0 += 16) {
    const bool has2 = (tb0 + 8) < ntt;
    const int tt0 = tb0 + wave;
    const int tok0 = 16 * tt0 + (lane & 15);
    const bool live0 = tok0 < cnt;
    const int xoff0 = (live0 ? rows[r0 + tok0] : 0) * K + 8 * h;
    v8i a0 = {}, a1 = {}, a2 = {}, a3 = {};
    u32 cw[4][NL], nw[4][NL];
    ldwm<CD>(ws0, wave * tb, P, cw[0]);
    ldwm<CD>(ws1, wave * tb, P, cw[1]);
    ldwm<CD>(ws2, wave * tb, P, cw[2]);
    ldwm<CD>(ws3, wave * tb, P, cw[3]);
#pragma unroll
    for (int q = 0; q < 4; ++q)
      slab[0][q][wave * 32 + lane] = fragm<CD>(cw[q], P);
    m3_bar();
    if (has2) {
      const int tt1 = tb0 + 8 + wave;
      const int tok1 = 16 * tt1 + (lane & 15);
      const bool live1 = tok1 < cnt;
      const int xoff1 = (live1 ? rows[r0 + tok1] : 0) * K + 8 * h;
      v8i b0 = {}, b1 = {}, b2 = {}, b3 = {};
      for (int ch = 0; ch < NCH; ++ch) {
        const int buf = ch & 1;
        const int kbase = ch * BK;
        v2i xv0[4], xv1[4];
        if (tt0 < ntt) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            xv0[j] = __builtin_bit_cast(v2i, __builtin_amdgcn_raw_buffer_load_b64(xs, xoff0, 16 * (kbase + j), 0));
        }
        if (tt1 < ntt) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            xv1[j] = __builtin_bit_cast(v2i, __builtin_amdgcn_raw_buffer_load_b64(xs, xoff1, 16 * (kbase + j), 0));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const v2i w0 = slab[buf][0][j * 32 + lane];
          const v2i w1 = slab[buf][1][j * 32 + lane];
          const v2i w2 = slab[buf][2][j * 32 + lane];
          const v2i w3 = slab[buf][3][j * 32 + lane];
          if (tt0 < ntt) {
            a0 = mmaq(w0, xv0[j], a0); a1 = mmaq(w1, xv0[j], a1);
            a2 = mmaq(w2, xv0[j], a2); a3 = mmaq(w3, xv0[j], a3);
          }
          if (tt1 < ntt) {
            b0 = mmaq(w0, xv1[j], b0); b1 = mmaq(w1, xv1[j], b1);
            b2 = mmaq(w2, xv1[j], b2); b3 = mmaq(w3, xv1[j], b3);
          }
        }
        if (tt0 < ntt) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            xv0[j] = __builtin_bit_cast(v2i, __builtin_amdgcn_raw_buffer_load_b64(xs, xoff0, 16 * (kbase + 4 + j), 0));
        }
        if (tt1 < ntt) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            xv1[j] = __builtin_bit_cast(v2i, __builtin_amdgcn_raw_buffer_load_b64(xs, xoff1, 16 * (kbase + 4 + j), 0));
        }
        if (ch + 1 < NCH) {
          const int nk = (ch + 1) * BK + wave;
          ldwm<CD>(ws0, nk * tb, P, nw[0]);
          ldwm<CD>(ws1, nk * tb, P, nw[1]);
          ldwm<CD>(ws2, nk * tb, P, nw[2]);
          ldwm<CD>(ws3, nk * tb, P, nw[3]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const v2i w0 = slab[buf][0][(4 + j) * 32 + lane];
          const v2i w1 = slab[buf][1][(4 + j) * 32 + lane];
          const v2i w2 = slab[buf][2][(4 + j) * 32 + lane];
          const v2i w3 = slab[buf][3][(4 + j) * 32 + lane];
          if (tt0 < ntt) {
            a0 = mmaq(w0, xv0[j], a0); a1 = mmaq(w1, xv0[j], a1);
            a2 = mmaq(w2, xv0[j], a2); a3 = mmaq(w3, xv0[j], a3);
          }
          if (tt1 < ntt) {
            b0 = mmaq(w0, xv1[j], b0); b1 = mmaq(w1, xv1[j], b1);
            b2 = mmaq(w2, xv1[j], b2); b3 = mmaq(w3, xv1[j], b3);
          }
        }
        if (ch + 1 < NCH) {
          const int nbuf = buf ^ 1;
#pragma unroll
          for (int q = 0; q < 4; ++q)
            slab[nbuf][q][wave * 32 + lane] = fragm<CD>(nw[q], P);
          m3_bar();
        }
      }
      if (live0) {
        const int xr0 = rows[r0 + tok0];
        const float s0 = sx[xr0];
        const long long z0 = c256_ * (long long)sa[xr0];
        epi_vec(a0, 4 * np + 0, r0 + tok0, s0, z0);
        epi_vec(a1, 4 * np + 1, r0 + tok0, s0, z0);
        epi_vec(a2, 4 * np + 2, r0 + tok0, s0, z0);
        epi_vec(a3, 4 * np + 3, r0 + tok0, s0, z0);
      }
      if (live1) {
        const int xr1 = rows[r0 + tok1];
        const float s1 = sx[xr1];
        const long long z1 = c256_ * (long long)sa[xr1];
        epi_vec(b0, 4 * np + 0, r0 + tok1, s1, z1);
        epi_vec(b1, 4 * np + 1, r0 + tok1, s1, z1);
        epi_vec(b2, 4 * np + 2, r0 + tok1, s1, z1);
        epi_vec(b3, 4 * np + 3, r0 + tok1, s1, z1);
      }
    } else {
      for (int ch = 0; ch < NCH; ++ch) {
        const int buf = ch & 1;
        const int kbase = ch * BK;
        v2i xv[BK];
        if (tt0 < ntt) {
#pragma unroll
          for (int j = 0; j < BK; ++j)
            xv[j] = __builtin_bit_cast(v2i, __builtin_amdgcn_raw_buffer_load_b64(xs, xoff0, 16 * (kbase + j), 0));
        }
        if (ch + 1 < NCH) {
          const int nk = (ch + 1) * BK + wave;
          ldwm<CD>(ws0, nk * tb, P, nw[0]);
          ldwm<CD>(ws1, nk * tb, P, nw[1]);
          ldwm<CD>(ws2, nk * tb, P, nw[2]);
          ldwm<CD>(ws3, nk * tb, P, nw[3]);
        }
        if (tt0 < ntt) {
#pragma unroll
          for (int j = 0; j < BK; ++j) {
            a0 = mmaq(slab[buf][0][j * 32 + lane], xv[j], a0);
            a1 = mmaq(slab[buf][1][j * 32 + lane], xv[j], a1);
            a2 = mmaq(slab[buf][2][j * 32 + lane], xv[j], a2);
            a3 = mmaq(slab[buf][3][j * 32 + lane], xv[j], a3);
          }
        }
        if (ch + 1 < NCH) {
          const int nbuf = buf ^ 1;
#pragma unroll
          for (int q = 0; q < 4; ++q)
            slab[nbuf][q][wave * 32 + lane] = fragm<CD>(nw[q], P);
          m3_bar();
        }
      }
      if (live0) {
        const int xr0 = rows[r0 + tok0];
        const float s0 = sx[xr0];
        const long long z0 = c256_ * (long long)sa[xr0];
        epi_vec(a0, 4 * np + 0, r0 + tok0, s0, z0);
        epi_vec(a1, 4 * np + 1, r0 + tok0, s0, z0);
        epi_vec(a2, 4 * np + 2, r0 + tok0, s0, z0);
        epi_vec(a3, 4 * np + 3, r0 + tok0, s0, z0);
      }
    }
    if (tb0 + 16 < ntt) m3_bar();
  }
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 12))) void tqd4i_gu_pf_n4_g8(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab,
    const int* __restrict__ rows, const signed char* __restrict__ X,
    const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  __shared__ v2i slab[2][4][8 * 32];  // 16,384 B LDS (4 WGs/CU!) shared across {t2..t6, plain8}
  const int np = blockIdx.x, item = blockIdx.y;
  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt == 0) return;
  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* rec = (const char*)recs[us];
  const char* meta_ = (const char*)recs[us + 2];
  const int cd = mix_code<true>(meta_);
  switch (cd) {
    case 0: case 1: case 2: t4i_gu_db8_n4_mix_impl<2>(rec, meta_, cd, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 3: t4i_gu_db8_n4_mix_impl<3>(rec, meta_, 3, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 4: t4i_gu_db8_n4_mix_impl<4>(rec, meta_, 4, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 5: t4i_gu_db8_n4_mix_impl<5>(rec, meta_, 5, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 6: t4i_gu_db8_n4_mix_impl<6>(rec, meta_, 6, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 7: t4i_gu_db8_n4_mix_impl<7>(rec, meta_, 7, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 8: t4i_gu_db8_n4_mix_impl<8>(rec, meta_, 8, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 9: t4i_gu_db8_n4_mix_impl<9>(rec, meta_, 9, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 10: t4i_gu_db8_n4_mix_impl<10>(rec, meta_, 10, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 11: t4i_gu_db8_n4_mix_impl<11>(rec, meta_, 11, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 12: t4i_gu_db8_n4_mix_impl<12>(rec, meta_, 12, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 13: t4i_gu_db8_n4_mix_impl<13>(rec, meta_, 13, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 14: t4i_gu_db8_n4_mix_impl<14>(rec, meta_, 14, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    default: __builtin_trap();
  }
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 12))) void tqd4i_gu_pf_n4_g8_i512(
    const unsigned long long* __restrict__ recs, const int* __restrict__ tab,
    const int* __restrict__ rows, const signed char* __restrict__ X,
    const float* __restrict__ sx, const int* __restrict__ sa, unsigned short* __restrict__ Y) {
  __shared__ v2i slab[2][4][8 * 32];  // 16,384 B LDS (4 WGs/CU!) shared across {t2..t6, plain8}
  const int np = blockIdx.x, item = blockIdx.y;
  const int slot = tab[3 * item], cnt = tab[3 * item + 1], r0 = tab[3 * item + 2];
  if (cnt == 0) return;
  const int us = __builtin_amdgcn_readfirstlane(slot);
  const char* rec = (const char*)recs[us];
  const char* meta_ = (const char*)recs[us + 2];
  const int cd = mix_code<true>(meta_);
  switch (cd) {
    case 0: case 1: case 2: t4i_gu_db8_n4_mix_impl<2, 1024>(rec, meta_, cd, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 3: t4i_gu_db8_n4_mix_impl<3, 1024>(rec, meta_, 3, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 4: t4i_gu_db8_n4_mix_impl<4, 1024>(rec, meta_, 4, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 5: t4i_gu_db8_n4_mix_impl<5, 1024>(rec, meta_, 5, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 6: t4i_gu_db8_n4_mix_impl<6, 1024>(rec, meta_, 6, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 7: t4i_gu_db8_n4_mix_impl<7, 1024>(rec, meta_, 7, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 8: t4i_gu_db8_n4_mix_impl<8, 1024>(rec, meta_, 8, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 9: t4i_gu_db8_n4_mix_impl<9, 1024>(rec, meta_, 9, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 10: t4i_gu_db8_n4_mix_impl<10, 1024>(rec, meta_, 10, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 11: t4i_gu_db8_n4_mix_impl<11, 1024>(rec, meta_, 11, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 12: t4i_gu_db8_n4_mix_impl<12, 1024>(rec, meta_, 12, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 13: t4i_gu_db8_n4_mix_impl<13, 1024>(rec, meta_, 13, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    case 14: t4i_gu_db8_n4_mix_impl<14, 1024>(rec, meta_, 14, np, cnt, r0, rows, X, sx, sa, Y, slab); break;
    default: __builtin_trap();
  }
}

'''

TOK_ROW_1BAR = r'''// QW4-W8d: 1-barrier register FWHT-2048 using only 2,048 floats (8 KiB) of LDS instead of 4,096
// ping-pong (16 KiB) + 3 barriers, and caching the 1 sig word once per thread (100% bit-exact).
static __device__ __forceinline__ void t4b_tok_row(const unsigned short* __restrict__ x, const u32* __restrict__ sig,
                                                   signed char* __restrict__ X, float* __restrict__ sx,
                                                   int* __restrict__ sa, const int row, float* __restrict__ s) {
#pragma clang fp contract(off)
  __shared__ float red[8];
  __shared__ int redi[8];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const uint4 raw = *reinterpret_cast<const uint4*>(x + (size_t)row * 2048 + tid * 8);
  const u32 w4[4] = {raw.x, raw.y, raw.z, raw.w};
  const u32 sb = sig[(tid * 8) >> 5] >> ((tid * 8) & 31);
  float v[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const float fv = __uint_as_float((j & 1) ? (w4[j >> 1] & 0xFFFF0000u) : (w4[j >> 1] << 16));
    v[j] = ((sb >> j) & 1u) ? -fv : fv;
  }
  t4b_bfly8(v);
#pragma unroll
  for (int m = 1; m < 32; m <<= 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = t4b_bfly(v[j], lane, m);
  *reinterpret_cast<float4*>(s + tid * 8) = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(s + tid * 8 + 4) = make_float4(v[4], v[5], v[6], v[7]);
  __syncthreads();
#pragma unroll
  for (int e2 = 0; e2 < 2; ++e2) {
    float u[8][4];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(s + (lane + w * 32) * 8 + e2 * 4);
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
      for (int w = 1; w < 8; ++w) r = (wave == w) ? u[w][e] : r;
      v[e2 * 4 + e] = r;
    }
  }
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    v[j] = v[j] * INV2048;
    am = fmaxf(am, fabsf(v[j]));
  }
  const float sc = fmaxf(__fdiv_rn(bmax256(am, red), 127.f), 1e-30f);
  u32 lo = 0, hi = 0;
  int sum = 0;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int q = q8c(v[j], sc);
    sum += q;
    if (j < 4) lo |= ((u32)q & 0xFFu) << (8 * j); else hi |= ((u32)q & 0xFFu) << (8 * (j - 4));
  }
  *reinterpret_cast<uint2*>(X + (size_t)row * 2048 + tid * 8) = make_uint2(lo, hi);
  sum = bsum256(sum, redi);
  if (tid == 0) {
    sx[row] = sc;
    sa[row] = sum;
  }
}'''

EPI_BLOCK_HW16_AND_H512 = r'''
// Half-wave (16 lanes/row, 16 rows/WG) BF16 L16 inverse Hadamard-128 + out_signs epilogue (matches tqd46_back).
static __device__ __forceinline__ void t4b_epi_block_hw16(
    unsigned short* __restrict__ Y, const u32* __restrict__ sig,
    const int row0, const int M, const int nb, const unsigned short* __restrict__ s) {
#pragma clang fp contract(off)
  const int tid = threadIdx.x, hw_id = tid >> 4, hl = tid & 15;
  const int n0 = nb * 128 + 8 * hl;
  const u32 sig8 = (sig[n0 >> 5] >> (n0 & 31)) & 0xFFu;
  u32 sb[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) sb[j] = ((sig8 >> j) & 1u) ? 0x80000000u : 0u;
  for (int m = hw_id; m < M; m += 16) {
    const uint4 r4 = *reinterpret_cast<const uint4*>(s + m * 136 + 8 * hl);
    const u32 rw[4] = {r4.x, r4.y, r4.z, r4.w};
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[2 * j] = bf16f((unsigned short)(rw[j] & 0xFFFFu));
      v[2 * j + 1] = bf16f((unsigned short)(rw[j] >> 16));
    }
    t4b_bfly8(v);
#pragma unroll
    for (int k = 1; k < 16; k <<= 1)
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = t4b_bfly(v[j], hl, k);
    u32 w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float y0 = __uint_as_float(__float_as_uint(v[2 * j] * INV128) ^ sb[2 * j]);
      const float y1 = __uint_as_float(__float_as_uint(v[2 * j + 1] * INV128) ^ sb[2 * j + 1]);
      w[j] = (u32)bf16_rne(y0) | ((u32)bf16_rne(y1) << 16);
    }
    *reinterpret_cast<uint4*>(Y + (size_t)(row0 + m) * 2048 + n0) = make_uint4(w[0], w[1], w[2], w[3]);
  }
}

// Fused TP=2 cross-rank Hadamard-512 P2P channel (56 bytes, 8-byte aligned; matches H512Chan::blob).
struct H512Args {
  int4* peer_scr;
  const int4* my_scr;
  unsigned* peer_flags;
  const unsigned* my_flags;
  unsigned* seq;
  int stride16;
  int drain;
  int acq;
};

// Phase 1 of fused TP=2 rot_in=512: wave-per-row inverse gate_up H_128 + SwiGLU + local H_256 -> BF16
// stored in-place into GU16[r, 0..255] AND pushed via P2P into peer_scr[slot][r, 0..255].
static __device__ __forceinline__ void t4b_silu_h512_pre_row_wave(
    const int r, unsigned short* __restrict__ G, const u32* __restrict__ sig,
    int4* __restrict__ peer_slot, const int rank) {
#pragma clang fp contract(off)
  const int lane = threadIdx.x & 31;
  const int b0 = (8 * lane) & 31;
  const uint4 rg = *reinterpret_cast<const uint4*>(G + (size_t)r * 512 + 8 * lane);
  const uint4 ru = *reinterpret_cast<const uint4*>(G + (size_t)r * 512 + 256 + 8 * lane);
  const u32 wg[4] = {rg.x, rg.y, rg.z, rg.w}, wu[4] = {ru.x, ru.y, ru.z, ru.w};
  float g[8], u[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    g[j] = bf16f((unsigned short)((j & 1) ? (wg[j >> 1] >> 16) : (wg[j >> 1] & 0xFFFFu)));
    u[j] = bf16f((unsigned short)((j & 1) ? (wu[j >> 1] >> 16) : (wu[j >> 1] & 0xFFFFu)));
  }
  t4b_bfly8(g);
  t4b_bfly8(u);
#pragma unroll
  for (int m = 1; m < 16; m <<= 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      g[j] = t4b_bfly(g[j], lane, m);
      u[j] = t4b_bfly(u[j], lane, m);
    }
  const u32 sg_g = sig[(256 * rank + 8 * lane) >> 5];
  const u32 sg_u = sig[(512 + 256 * rank + 8 * lane) >> 5];
  const u32 sg_d = sig[96 + ((256 * rank + 8 * lane) >> 5)];
  float w[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float gv = ((sg_g >> (b0 + j)) & 1u) ? -(g[j] * INV128) : (g[j] * INV128);
    const float uv = ((sg_u >> (b0 + j)) & 1u) ? -(u[j] * INV128) : (u[j] * INV128);
    const float p = (gv * __builtin_amdgcn_rcpf(1.f + __expf(-gv))) * uv;
    w[j] = ((sg_d >> (b0 + j)) & 1u) ? -p : p;
  }
  t4b_bfly8(w);
#pragma unroll
  for (int st = 1; st < 32; st <<= 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = t4b_bfly(w[j], lane, st);
  u32 pk[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned short lo = bf16_rne(w[2 * j] * 0.0625f);
    const unsigned short hi = bf16_rne(w[2 * j + 1] * 0.0625f);
    pk[j] = (u32)lo | ((u32)hi << 16);
  }
  const int4 out4 = make_int4((int)pk[0], (int)pk[1], (int)pk[2], (int)pk[3]);
  *reinterpret_cast<int4*>(G + (size_t)r * 512 + 8 * lane) = out4;
  peer_slot[(size_t)r * 32 + lane] = out4;
}

// Phase 2 of fused TP=2 rot_in=512: wave-per-row cross-rank H_512 butterfly + int8 quantize (Q, sc, sa).
static __device__ __forceinline__ void t4b_h512_bfly_quant_row_wave(
    const int r, const unsigned short* __restrict__ G, const int4* __restrict__ my_slot,
    signed char* __restrict__ Q, float* __restrict__ sc, int* __restrict__ sa, const int rank) {
#pragma clang fp contract(off)
  const int lane = threadIdx.x & 31;
  const int4 a4 = *reinterpret_cast<const int4*>(G + (size_t)r * 512 + 8 * lane);
  const int4 p4 = my_slot[(size_t)r * 32 + lane];
  const u32 aw[4] = {(u32)a4.x, (u32)a4.y, (u32)a4.z, (u32)a4.w};
  const u32 pw[4] = {(u32)p4.x, (u32)p4.y, (u32)p4.z, (u32)p4.w};
  float y[8];
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const u32 ah = (j & 1) ? (aw[j >> 1] >> 16) : (aw[j >> 1] & 0xFFFFu);
    const u32 ph = (j & 1) ? (pw[j >> 1] >> 16) : (pw[j >> 1] & 0xFFFFu);
    const float av = bf16f((unsigned short)ah);
    const float pv = bf16f((unsigned short)ph);
    const float sd = (rank == 0) ? (av + pv) : (pv - av);
    y[j] = sd * 0.7071067811865475f;
    am = fmaxf(am, fabsf(y[j]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
  const float scl = fmaxf(am * (1.f / 127.f), 1e-30f);
  const float inv_scl = am > 0.f ? __fdiv_rn(127.f, am) : 1.f;
  u32 lo = 0, hi = 0;
  int sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int q = (int)fminf(fmaxf(rintf(y[j] * inv_scl), -127.f), 127.f);
    sum += q;
    if (j < 4) lo |= ((u32)q & 0xFFu) << (8 * j); else hi |= ((u32)q & 0xFFu) << (8 * (j - 4));
  }
  *reinterpret_cast<uint2*>(Q + (size_t)r * 256 + 8 * lane) = make_uint2(lo, hi);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
  if (lane == 0) {
    sc[r] = scl;
    sa[r] = sum;
  }
}
'''

BACK_I512_WRAPPER = r'''
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 12))) void tqd4_back_h2_tk_i512(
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
  tqd4_back_impl<-1, 512, false>(A, As, xgu, xdn, tile_expert, tile_row0, tile_rows, row_tok, meta, Pgu, Pdn, cgu, cdn, GU, Q, QS, Y,
      topk_w, route_pos, wsg, bi, sg, out, sync, T, Pmax, tc, tsh, tqs, XT, XS, XA, SAD, e_sh, rank, FarArgs{});
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 12))) void tqd4_back_h2_tk_r512(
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
    H512Args h512) {
  tqd4_back_impl<-1, 256, true>(A, As, xgu, xdn, tile_expert, tile_row0, tile_rows, row_tok, meta, Pgu, Pdn, cgu, cdn, GU, Q, QS, Y,
      topk_w, route_pos, wsg, bi, sg, out, sync, T, Pmax, tc, tsh, tqs, XT, XS, XA, SAD, e_sh, rank, FarArgs{}, h512);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 12))) void tqd4_back_h2_far_tk_r512(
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
    FarArgs fa, H512Args h512) {
  tqd4_back_impl<0, 256, true>(A, As, xgu, xdn, tile_expert, tile_row0, tile_rows, row_tok, meta, Pgu, Pdn, cgu, cdn, GU, Q, QS, Y,
      topk_w, route_pos, wsg, bi, sg, out, sync, T, Pmax, tc, tsh, tqs, XT, XS, XA, SAD, e_sh, rank, fa, h512);
}
'''


def patch_back_tp1(src):
    # 0. Include `sar_prims.h` for fused TP=2 rot_in=512 P2P handshake primitives.
    inc = '#include "macaq_i8.h"\n'
    assert src.count(inc) == 1
    src = src.replace(inc, inc + '#include "sar_prims.h"\n', 1)

    # 1. Inject `t4b_silu_row_wave_i512` right after `t4b_silu_row_wave`.
    t, _, k = fn_span(src, "t4b_silu_row_wave")
    src = src[:k] + "\n" + SILU_I512_HELPER + src[k:]

    # 1b. Replace `t4b_tok_row` with the 1-barrier 8 KiB LDS version (cuts LDS 19.9 -> 11.8 KiB)
    #     and inject `t4b_epi_block_hw16` + `H512Args` + H512 wave helpers right before `t4b_epi_block`.
    t, _, k = fn_span(src, "t4b_tok_row")
    src = src[:t] + TOK_ROW_1BAR + src[k:]
    t, _, k = fn_span(src, "t4b_epi_block")
    src = src[:t] + EPI_BLOCK_HW16_AND_H512.lstrip("\n") + "\n" + src[t:]

    # 2. Template `tqd4_back_impl` on `int IH = 256, bool R512 = false` with 8 KiB LDS (`t4l[2048]`),
    #    BF16 `L16` + `t4b_epi_block_hw16`, decoupled `tokc`, TP=1 (`IH == 512`), and fused TP=2 `R512`.
    old_sig = "template <int FMODE>\n__device__ __forceinline__ void tqd4_back_impl("
    new_sig = "template <int FMODE, int IH = 256, bool R512 = false>\n__device__ __forceinline__ void tqd4_back_impl("
    assert src.count(old_sig) == 1
    src = src.replace(old_sig, new_sig, 1)

    old_fa = "    const FarArgs fa) {"
    new_fa = "    const FarArgs fa, const H512Args h512 = H512Args{}) {"
    assert src.count(old_fa) == 1
    src = src.replace(old_fa, new_fa, 1)

    old_ih = (
        "  constexpr int IH = 256, NBG = 2 * IH / 128, NBD = 2048 / 128, K = 2048;\n"
        "  __shared__ int s_v, s_f0, s_f1, s_sl;\n"
        "  __shared__ __attribute__((aligned(16))) float t4l[4096];\n"
        "  const int tid = threadIdx.x;\n"
        "  int *const tk = sync, *const sgf = sync + 1, *const cdone = sync + 2, *const nbc = sync + 3;\n"
        "  int *const gdone = sync + 3 + NBD, *const sready = gdone + tc, *const ddone = sready + tc;\n"
        "  int *const tokc = ddone + tc;"
    )
    new_ih = (
        "  constexpr int NBG = 2 * IH / 128, NBD = 2048 / 128, K = 2048;\n"
        "  __shared__ int s_v, s_f0, s_f1, s_sl;\n"
        "  __shared__ __attribute__((aligned(16))) float t4l[2048];\n"
        "  const int tid = threadIdx.x;\n"
        "  int *const tk = sync, *const sgf = sync + 1, *const cdone = sync + 2, *const nbc = sync + 3;\n"
        "  int *const gdone = sync + 3 + NBD, *const sready = gdone + tc, *const ddone = sready + tc;\n"
        "  int *const tokc = ddone + tc, *const r512_done = tokc + 1, *const r512_ready = tokc + 2;"
    )
    assert src.count(old_ih) == 1
    src = src.replace(old_ih, new_ih, 1)

    # Decoupled tokc (lo16 = shared, hi16 = routed) matching tqd46_back.
    old_nt0 = (
        "      if (tid == 0) {   // the token rows still ran: wait them out, then free their count\n"
        "        while (__hip_atomic_load(tokc, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 2 * T)\n"
        "          __builtin_amdgcn_s_sleep(2);\n"
        "        *tokc = 0;\n"
        "      }"
    )
    new_nt0 = (
        "      if (tid == 0) {   // the token rows still ran: wait them out (lo16 = shared, hi16 = routed), then free\n"
        "        const int want = T | (T << 16);\n"
        "        while (__hip_atomic_load(tokc, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != want)\n"
        "          __builtin_amdgcn_s_sleep(2);\n"
        "        *tokc = 0;\n"
        "      }"
    )
    assert src.count(old_nt0) == 1
    src = src.replace(old_nt0, new_nt0, 1)

    old_tok_add = "      atomicAdd(tokc, 1);"
    new_tok_add = "      atomicAdd(tokc, u < T ? 1 : (1 << 16));"
    assert src.count(old_tok_add) == 1
    src = src.replace(old_tok_add, new_tok_add, 1)

    old_wait_tok = (
        "    auto wait_tok = [&]() {\n"
        "      if (tid == 0)\n"
        "        while (__hip_atomic_load(tokc, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 2 * T)\n"
        "          __builtin_amdgcn_s_sleep(2);\n"
        "      __syncthreads();\n"
        "      __threadfence();\n"
        "    };"
    )
    new_wait_tok = (
        "    auto wait_tok = [&]() {\n"
        "      if (tid == 0) {\n"
        "        if (shr) {\n"
        "          while ((__hip_atomic_load(tokc, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & 0xFFFF) < T)\n"
        "            __builtin_amdgcn_s_sleep(2);\n"
        "        } else {\n"
        "          while (((unsigned)__hip_atomic_load(tokc, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >> 16) < (unsigned)T)\n"
        "            __builtin_amdgcn_s_sleep(2);\n"
        "        }\n"
        "      }\n"
        "      __syncthreads();\n"
        "      __threadfence();\n"
        "    };"
    )
    assert src.count(old_wait_tok) == 1
    src = src.replace(old_wait_tok, new_wait_tok, 1)

    old_gu = (
        "    if (shr)\n"
        "      m7_i4_impl<8, 1, 1, true, true, false>(A, xgu, tile_expert, tile_row0, tile_rows, row_tok, meta, As, Pgu,\n"
        "                                             cgu, GU, 2 * IH, K, Pmax, j, tile, 0, NBG, wait_tok);\n"
        "    else if (GUT == 32)\n"
        "      t4b_body<512, 2048, 0u, 786432u, 8, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, j, 3 * e, M, row0,\n"
        "                                                          reinterpret_cast<int *>(t4l), t4l, wait_tok);\n"
        "    else if (GUT == 8)\n"
        "      t4b_body<512, 2048, 0u, 786432u, 2, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 4 * j + (tid >> 6), 3 * e,\n"
        "                                                          M, row0, reinterpret_cast<int *>(t4l), t4l, wait_tok);\n"
        "    else\n"
        "      t4b_body<512, 2048, 0u, 786432u, 1, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 8 * j + (tid >> 5), 3 * e,\n"
        "                                                          M, row0, nullptr, t4l, wait_tok);"
    )
    new_gu = (
        "    if (shr) {\n"
        "      m7_i4_impl<8, 1, 1, true, true, false>(A, xgu, tile_expert, tile_row0, tile_rows, row_tok, meta, As, Pgu,\n"
        "                                             cgu, GU, 2 * IH, K, Pmax, j, tile, 0, NBG, wait_tok);\n"
        "    } else if constexpr (IH == 256) {\n"
        "      if (GUT == 8)\n"
        "        t4b_body<512, 2048, 0u, 786432u, 2, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 4 * j + (tid >> 6), 3 * e,\n"
        "                                                            M, row0, reinterpret_cast<int *>(t4l),\n"
        "                                                            reinterpret_cast<unsigned short *>(t4l), wait_tok);\n"
        "      else\n"
        "        t4b_body<512, 2048, 0u, 786432u, 1, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 8 * j + (tid >> 5), 3 * e,\n"
        "                                                            M, row0, nullptr,\n"
        "                                                            reinterpret_cast<unsigned short *>(t4l), wait_tok);\n"
        "    } else {\n"
        "      if (GUT == 16)\n"
        "        t4b_body<2 * IH, 2048, 0u, 0u, 2, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 4 * j + (tid >> 6), 3 * e,\n"
        "                                                          M, row0, reinterpret_cast<int *>(t4l),\n"
        "                                                          reinterpret_cast<unsigned short *>(t4l), wait_tok);\n"
        "      else\n"
        "        t4b_body<2 * IH, 2048, 0u, 0u, 1, 1, true, false>(xgu, row_tok, XT, XS, XA, GU16, 8 * j + (tid >> 5), 3 * e,\n"
        "                                                          M, row0, nullptr,\n"
        "                                                          reinterpret_cast<unsigned short *>(t4l), wait_tok);\n"
        "    }"
    )
    assert src.count(old_gu) == 1
    src = src.replace(old_gu, new_gu, 1)

    old_silu = (
        "    if (shr) {\n"
        "      const float *__restrict__ tdn = (const float *)(uintptr_t)xdn[3 * (size_t)e + 2];\n"
        "      for (int m = tid >> 5; m < M; m += 8) m7_silu_row_wave(row0 + m, GU, tdn, Q, QS, IH);\n"
        "    } else {\n"
        "      const u32 *__restrict__ sig = (const u32 *)(uintptr_t)xdn[3 * (size_t)e + 2];\n"
        "      for (int m = tid >> 5; m < M; m += 8) t4b_silu_row_wave(row0 + m, GU16, sig, Q, QS, SAD, rank);\n"
        "    }\n"
        "    __syncthreads();\n"
        "    if (tid == 0) {\n"
        "      __threadfence();\n"
        "      __hip_atomic_store(&sready[tile], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);\n"
        "    }"
    )
    new_silu = (
        "    if (shr) {\n"
        "      const float *__restrict__ tdn = (const float *)(uintptr_t)xdn[3 * (size_t)e + 2];\n"
        "      for (int m = tid >> 5; m < M; m += 8) m7_silu_row_wave(row0 + m, GU, tdn, Q, QS, IH);\n"
        "      __syncthreads();\n"
        "      if (tid == 0) {\n"
        "        __threadfence();\n"
        "        __hip_atomic_store(&sready[tile], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);\n"
        "      }\n"
        "    } else if constexpr (R512) {\n"
        "      const u32 *__restrict__ sig = (const u32 *)(uintptr_t)xdn[3 * (size_t)e + 2];\n"
        "      const u32 s_h = __builtin_amdgcn_readfirstlane((int)__hip_atomic_load(h512.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1);\n"
        "      int4 *peer_slot = h512.peer_scr + (long)(s_h & 1u) * (long)h512.stride16;\n"
        "      for (int m = tid >> 5; m < M; m += 8) t4b_silu_h512_pre_row_wave(row0 + m, GU16, sig, peer_slot, rank);\n"
        "      sar::drain_and_sync(h512.drain);\n"
        "      if (tid == 0) {\n"
        "        const int sh_tiles = (meta[2] >= 0) ? ((T + 15) >> 4) : 0;\n"
        "        const int n_rtiles = ntile - sh_tiles;\n"
        "        if (__hip_atomic_fetch_add(r512_done, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == n_rtiles - 1) {\n"
        "          *r512_done = 0;\n"
        "          *h512.seq = s_h;\n"
        "          sar::signal_wait(h512.peer_flags, h512.my_flags, s_h);\n"
        "          __hip_atomic_store(r512_ready, (int)s_h, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);\n"
        "        }\n"
        "      }\n"
        "    } else {\n"
        "      const u32 *__restrict__ sig = (const u32 *)(uintptr_t)xdn[3 * (size_t)e + 2];\n"
        "      if constexpr (IH == 256) {\n"
        "        for (int m = tid >> 5; m < M; m += 8) t4b_silu_row_wave(row0 + m, GU16, sig, Q, QS, SAD, rank);\n"
        "      } else {\n"
        "        const char *meta_e = (const char *)(uintptr_t)xgu[3 * (size_t)e + 2];\n"
        "        const int rot_code = __builtin_amdgcn_readfirstlane((int)((*(const u32 *)(meta_e + 12u) >> 16) & 0xFFu));\n"
        "        for (int m = tid >> 5; m < M; m += 8) t4b_silu_row_wave_i512(row0 + m, GU16, sig, Q, QS, SAD, rot_code);\n"
        "      }\n"
        "      __syncthreads();\n"
        "      if (tid == 0) {\n"
        "        __threadfence();\n"
        "        __hip_atomic_store(&sready[tile], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);\n"
        "      }\n"
        "    }"
    )
    assert src.count(old_silu) == 1
    src = src.replace(old_silu, new_silu, 1)

    old_dn = (
        "    const int row0 = tile_row0[tile], M = tile_rows[tile];\n"
        "    t4b_body<2048, 256, 787712u, 1180928u, 1, 1, false, true>(xgu, nullptr, Q, QS, SAD, Y16, nb * 8 + (tid >> 5),\n"
        "                                                            3 * e, M, row0, nullptr, t4l, wait_silu);\n"
        "    __syncthreads();\n"
        "    t4b_epi_block(Y16, (const u32 *)(uintptr_t)xdn[3 * (size_t)e + 2] + 32, row0, M, nb, t4l);"
    )
    new_dn = (
        "    const int row0 = tile_row0[tile], M = tile_rows[tile];\n"
        "    unsigned short *const L16 = reinterpret_cast<unsigned short *>(t4l);\n"
        "    if constexpr (R512) {\n"
        "      if (nb == 0) {\n"
        "        if (tid == 0) {\n"
        "          int sv;\n"
        "          while ((sv = __hip_atomic_load(r512_ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) == 0)\n"
        "            __builtin_amdgcn_s_sleep(2);\n"
        "          s_sl = sv;\n"
        "        }\n"
        "        __syncthreads();\n"
        "        sar::acquire_opt(h512.acq);\n"
        "        const u32 s_got = (u32)__builtin_amdgcn_readfirstlane(s_sl);\n"
        "        const int4 *my_slot = h512.my_scr + (long)(s_got & 1u) * (long)h512.stride16;\n"
        "        for (int m = tid >> 5; m < M; m += 8) t4b_h512_bfly_quant_row_wave(row0 + m, GU16, my_slot, Q, QS, SAD, rank);\n"
        "        __syncthreads();\n"
        "        if (tid == 0) {\n"
        "          __threadfence();\n"
        "          __hip_atomic_store(&sready[tile], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);\n"
        "        }\n"
        "        t4b_body<2048, 256, 787712u, 1180928u, 1, 1, false, true>(xgu, nullptr, Q, QS, SAD, Y16, nb * 8 + (tid >> 5),\n"
        "                                                                  3 * e, M, row0, nullptr, L16, mx_nobar{});\n"
        "      } else {\n"
        "        t4b_body<2048, 256, 787712u, 1180928u, 1, 1, false, true>(xgu, nullptr, Q, QS, SAD, Y16, nb * 8 + (tid >> 5),\n"
        "                                                                  3 * e, M, row0, nullptr, L16, wait_silu);\n"
        "      }\n"
        "    } else if constexpr (IH == 256) {\n"
        "      t4b_body<2048, 256, 787712u, 1180928u, 1, 1, false, true>(xgu, nullptr, Q, QS, SAD, Y16, nb * 8 + (tid >> 5),\n"
        "                                                                3 * e, M, row0, nullptr, L16, wait_silu);\n"
        "    } else {\n"
        "      t4b_body<2048, IH, 1u, 0u, 1, 1, false, true>(xgu, nullptr, Q, QS, SAD, Y16, nb * 8 + (tid >> 5),\n"
        "                                                    3 * e, M, row0, nullptr, L16, wait_silu);\n"
        "    }\n"
        "    m3_bar();\n"
        "    t4b_epi_block_hw16(Y16, (const u32 *)(uintptr_t)xdn[3 * (size_t)e + 2] + 32, row0, M, nb, L16);"
    )
    assert src.count(old_dn) == 1
    src = src.replace(old_dn, new_dn, 1)

    old_cdone = (
        "  if (tid == 0 && atomicAdd(cdone, 1) == NBD - 1) {    // the last slice: the gate flag + token count are free\n"
        "    *cdone = 0;\n"
        "    *tokc = 0;\n"
        "    __hip_atomic_store(sgf, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);\n"
        "  }"
    )
    new_cdone = (
        "  if (tid == 0 && atomicAdd(cdone, 1) == NBD - 1) {    // the last slice: the gate flag + token count are free\n"
        "    *cdone = 0;\n"
        "    *tokc = 0;\n"
        "    if constexpr (R512) *r512_ready = 0;\n"
        "    __hip_atomic_store(sgf, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);\n"
        "  }"
    )
    assert src.count(old_cdone) == 1
    src = src.replace(old_cdone, new_cdone, 1)

    # 3. Inject `tqd4_silu_w8_t256_i512` right after `tqd4_silu_w8_t256`.
    t, _, k = fn_span(src, "tqd4_silu_w8_t256")
    src = src[:k] + "\n" + SILU_W8_I512_KERNEL + src[k:]

    # 4. Inject fast prefill kernels (`tqd4i_dn_pf_epi_w4n2{,_i512}`, `tqd4i_gu_pf_n4_g8{,_i512}`) before `tqd4i_dn_pf_epi`.
    marker = 'extern "C" __global__ __launch_bounds__(256) void tqd4i_dn_pf_epi('
    assert src.count(marker) == 1
    src = src.replace(marker, BACK_FAST_PREFILL + marker, 1)

    # 5. Inject `tqd4_back_h2_tk_i512`, `tqd4_back_h2_tk_r512`, and `tqd4_back_h2_far_tk_r512` before `tqd4_back_h2_tk`,
    #    and enforce 12 waves/SIMD (3 WGs/CU) on `tqd4_back_h2_tk` / `tqd4_back_h2_far_tk` (0 spills!).
    bk_marker = 'extern "C" __global__ __launch_bounds__(256) void tqd4_back_h2_tk('
    assert src.count(bk_marker) == 1
    src = src.replace(
        bk_marker,
        BACK_I512_WRAPPER.lstrip("\n")
        + '\nextern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 12))) void tqd4_back_h2_tk(',
        1,
    )
    far_marker = 'extern "C" __global__ __launch_bounds__(256) void tqd4_back_h2_far_tk('
    assert src.count(far_marker) == 1
    src = src.replace(
        far_marker,
        'extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 12))) void tqd4_back_h2_far_tk(',
        1,
    )
    return src


def derive(src, bodies, epis, gen):
    src = src.replace("#define C256 7296\n", "")
    src = re.sub(r"// the t4 unit[^\n]*\n#define KUNIT [^\n]*\n", "", src)
    assert "#define KUNIT" not in src and "#define C256" not in src
    src = src.replace("__device__ __forceinline__ v8i mmaq(", mixlib() + "__device__ __forceinline__ v8i mmaq(", 1)
    for e in epis:
        src = mix_epi_def(src, e)
    for b in bodies:
        src = mix_body(src, b)
    n1, n2 = src.count("0u, 524288u"), src.count("525568u, 787712u")
    src = src.replace("525568u, 787712u", "787712u, 1180928u").replace("0u, 524288u", "0u, 786432u")
    assert n1 and n2 and "524288u" not in src and "525568u" not in src
    assert "C256" not in src.replace("c256", "") and "KUNIT" not in src
    if gen == "tqd4.hip":
        glue_marker = "\n// ------------------------------------------------------------------------------------------------- the route glue"
        assert src.count(glue_marker) == 1
        src = src.replace(glue_marker, "\n" + FRONT_I512 + glue_marker, 1)
    else:
        src = patch_back_tp1(src)
    first = src.index("\n") + 1
    return (
        f"// GENERATED by tools/gen_tqdmix.py from {gen} -- do not edit. FITQ-I2: generic-by-code tqd expert\n"
        "// bodies for ALL FITQ bitwidths (t2, t2p5, t3, t3p5, t4, t5, t6, plain8; compact xptr-aware; TP=2 & TP=1).\n"
        + src[first:]
    )


def main():
    jobs = [
        ("tqd4.hip", "tqdmix.hip", ["body", "body_pf"], ["epi"]),
        ("tqd4_back.hip", "tqdmix_back.hip", ["t4b_body", "t4h_pf", "t4i_dn_pf", "t4i_gu_n2"],
         ["epi", "epi_l", "t4i_epi_l"]),
    ]
    bad = 0
    for a, b, bodies, epis in jobs:
        with open(os.path.join(HIP, a)) as f:
            out = derive(f.read(), bodies, epis, a)
        p = os.path.join(HIP, b)
        if "--check" in sys.argv:
            cur = open(p).read() if os.path.exists(p) else ""
            if cur != out:
                print(f"STALE {b}")
                bad = 1
        else:
            with open(p, "w") as f:
                f.write(out)
            print(f"wrote {p} ({out.count(chr(10))} lines)")
    sys.exit(bad)


if __name__ == "__main__":
    main()
