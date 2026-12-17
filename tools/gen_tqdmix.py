#!/usr/bin/env python3
"""FITQ-I2: derive the GENERIC-BY-CODE expert bodies `crates/saber-kernels/hip/tqdmix.hip` and `tqdmix_back.hip` from
the committed t4 bodies (`tqd4.hip`, tools/gen_tqd4.py; `tqd4_back.hip`, tools/gen_tqd4_back.py) for FITQ-I1's
tag-5 `TqdMix` tier (a FITQ file's routed experts; FITQ by Morrowmake, Apache-2.0, docs/FITQ-IMPORT.md).

Every symbol keeps its name, arguments and grid (the engine loads `tqdmix` / `tqdmix_back` IN PLACE of `tqd4` /
`tqd4_back` on a tag-5 boot). What changes, mechanically:
  - the record layout: gate_up (WOFF 0, SOFF 786,432), down (WOFF 787,712, SOFF 1,180,928) -- record_layout_tqdmix
    at Qwen4's tp2 half; the signs ride the xptr table (sub[5]) as before;
  - each record-reading body reads its projection's code (meta word 3: gu | dn << 8) and unit (meta words 4 / 5)
    from the record, scalar, and runs its t4 tail as a generic lambda instantiated per code (t3 t3p5 t4 t5 t6 =
    idx 2..6; another idx traps): the lane plan = TQD-ADOPT's table form (tools/gen_tqdx.py `plan_row`, byte-exact
    for all 7 codes in its probe), the tile stride = the code's words a tile x 4, the centre = the code's c256, the
    epilogue's unit = the record's (unit / 256 exact, a power-of-two scaling);
  - nothing else: the GEMM order, the epilogue op order, the glue kernels and the fused back half's phases are the
    t4 file's text.
  python3 tools/gen_tqdmix.py          (write)       python3 tools/gen_tqdmix.py --check   (fail if stale)
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_tqdx as X  # noqa: E402

HIP = os.path.join(os.path.dirname(HERE), "crates", "saber-kernels", "hip")
CODES = ["t3", "t3p5", "t4", "t5", "t6"]  # meta idx 2..6
IDX0 = 2
FAM = {"sy": "SY", "q2": "Q2"}
META = 787456


def fam(code):
    f, _, _, _, _, fb = X.CODE[code]
    return FAM.get(f) or {2: "Q3F2", 3: "Q3F3", 4: "Q3F4"}[fb]


def mixlib():
    rows = []
    for c in CODES:
        t = []
        for lane in range(32):
            t += X.plan_row(c, lane)
        rows.append("  {" + ", ".join(f"0x{v:X}u" for v in t) + "}")
    spec = "\n".join(
        f"template <> struct MixC<{IDX0 + i}> {{ static constexpr int fam = {fam(c)}, nl = {X.nl(c)}, "
        f"tb = {4 * X.CODE[c][1]}, c256 = {X.CODE[c][2]}; }};  // {c}"
        for i, c in enumerate(CODES))
    c256_cases = " : ".join(f"cd == {IDX0 + i} ? {X.CODE[c][2]}ll" for i, c in enumerate(CODES[:-1]))
    c256_fn = f"__device__ __forceinline__ long long mix_centre(int cd) {{ return {c256_cases} : {X.CODE[CODES[-1]][2]}ll; }}"
    return f"""// ---- FITQ-I2: the generic-by-code decode (TQD-ADOPT's lane-plan table form, tools/gen_tqdx.py) ----
enum MixFam {{ SY = 0, Q2 = 1, Q3F2 = 2, Q3F3 = 3, Q3F4 = 4 }};
template <int CD> struct MixC;
{spec}
template <int V> struct MixIC {{ static constexpr int value = V; }};
{c256_fn}
// lane plans a code (idx 2..6), 20 words a lane: off[6] sh[2] ka[2] kb[2] fsa[2] fma[2] fsb[2] fmb[2]
__device__ const u32 MIX_PLAN[{len(CODES)}][32 * 20] = {{
{(','+chr(10)).join(rows)}
}};
template <int CD>
struct PlanM {{
  static constexpr int NL = MixC<CD>::nl;
  static constexpr int FAM = MixC<CD>::fam;
  u32 off[NL], sh[2], ka[2];
  u32 kb[FAM >= Q3F2 ? 2 : 1];
  u32 fsa[FAM != SY ? 2 : 1];
  __device__ __forceinline__ explicit PlanM(int lane) {{
    const u32* r = MIX_PLAN[CD - {IDX0}] + lane * 20;
#pragma unroll
    for (int i = 0; i < NL; i++) off[i] = r[i];
#pragma unroll
    for (int j = 0; j < 2; j++) {{
      sh[j] = r[6 + j];
      ka[j] = r[8 + j];
      if constexpr (FAM >= Q3F2) kb[j] = r[10 + j];
      if constexpr (FAM != SY) fsa[j] = r[12 + j];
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
  if constexpr (F == SY) {{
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
        const u32* mr = MIX_PLAN[CD - {IDX0}] + ln * 20;
        const u32 f = ((w[2 + 2 * j] >> P.fsa[j]) & mr[14 + j]) | ((w[3 + 2 * j] >> mr[16 + j]) & mr[18 + j]);
        r[j] = (int)((c << 2) + f * 7u);
      }}
    }}
  }}
  return r;
}}
// the record's meta (32 B at {META}): word 3 = gu idx | dn idx << 8 | 0x5D << 24, words 4 / 5 = gu / dn unit bits
template <bool GU>
__device__ __forceinline__ int mix_code(const char* rec) {{
  const u32 c = *(const u32*)(rec + {META}u + 12u);
  return __builtin_amdgcn_readfirstlane((int)(GU ? (c & 0xFFu) : ((c >> 8) & 0xFFu)));
}}
template <bool GU>
__device__ __forceinline__ float mix_ku(const char* rec) {{
  const u32 u = *(const u32*)(rec + {META}u + (GU ? 16u : 20u));
  return __uint_as_float((u32)__builtin_amdgcn_readfirstlane((int)u)) * (1.0f / 256.0f);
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


EPI_CALL = re.compile(r"(\b(?:t4i_epi_l|epi_l|epi)\([^;]*?)\);")


def mix_body(src, name):
    t, b, k = fn_span(src, name)
    fn = src[t:k]
    head, body = fn[:b - t + 1], fn[b - t + 1:-1]
    gu = "WOFF == 0u"
    pl = "  const Plan4 P(lane);\n"
    assert body.count(pl) == 1, name
    pre, suf = body.split(pl)

    # Split out code-independent tail so LLVM does NOT duplicate the WMMA/reduction/epilogue loops
    # 5x across `switch (cd_)` (WS-6: eliminates SGPR spills & cuts VGPRs to tqd4 parity).
    prefill_split = "  const __amdgpu_buffer_rsrc_t xs = RSRC(X);\n"
    decode_split = "  if constexpr (NW > 1) {\n"
    is_prefill_slab = name in ("body_pf", "t4h_pf", "t4i_dn_pf", "t4i_gu_n2")
    if is_prefill_slab:
        assert prefill_split in suf, name
        mid, tail = suf.split(prefill_split, 1)
        tail = prefill_split + tail
        # Hoist loop-independent declarations used by `tail` out of the switched decode lambda.
        hoist = ""
        for decl in ("  v2i a[KT];\n", "  const int h = lane >> 4;\n", "  const int nt = nb * 8 + wave;\n"):
            if decl in mid:
                mid = mid.replace(decl, "")
                hoist += decl
    else:
        assert decode_split in suf, name
        # Also hoist `h`, `xoff`, `xs`, `acc` before `switch (cd_)` so only the K-loop is switched.
        ws_marker = "  const __amdgpu_buffer_rsrc_t ws = "
        assert ws_marker in suf, name
        h_part, rest = suf.split(ws_marker, 1)
        hoist = h_part
        # Move `v8i acc[MT];` initialization before `ws` (outside the switch)
        acc_re = re.compile(r"  v8i acc\[MT\];\n#pragma unroll\n  for \(int m = 0; m < MT; m\+\+\) acc\[m\] = \(v8i\)\{0, 0, 0, 0, 0, 0, 0, 0\};\n")
        m_acc = acc_re.search(rest)
        assert m_acc, name
        hoist += m_acc.group(0)
        rest = ws_marker + rest[:m_acc.start()] + rest[m_acc.end():]
        mid, tail = rest.split(decode_split, 1)
        tail = decode_split + tail

    mid = mid.replace("ldw4(", "ldwm<CD>(").replace("frag4(", "fragm<CD>(")
    mid = mid.replace("[3]", "[MixC<CD>::nl]")
    mid = re.sub(r"for \(int i = 0; i < 3; i\+\+\) cw(\[d\])?\[i\] = nw",
                 r"for (int i = 0; i < MixC<CD>::nl; i++) cw\1[i] = nw", mid)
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
    # In t4b_body, cap pipelined weight group depth D to 4 when nl > 4 (t3p5/t5) so cw+nw <= 48 VGPRs.
    if name == "t4b_body":
        mid = mid.replace(
            "  constexpr int D = 8, J = KT / NW, NG = J / D;\n",
            "  constexpr int D = (MixC<CD>::nl > 4 ? 4 : 8), J = KT / NW, NG = J / D;\n",
        )
    assert "[3]" not in mid and "i < 3;" not in mid, name
    out = []
    for ln in mid.split("\n"):
        if "ldwm<CD>(" in ln or "RSRC(" in ln:
            ln = ln.replace(" * 128", " * MixC<CD>::tb")
        out.append(ln)
    mid = "\n".join(out)
    tail = EPI_CALL.sub(r"\1, ku_, c256_);", tail)
    # Load `ku_` and `c256_` AFTER `switch` (re-reading `mix_code` from L1 scalar cache so `cd_`,
    # `ku_`, and `c256_` do not hold 4 SGPRs live across the K-loop!).
    epi_meta = (
        "  const float ku_ = mix_ku<" + gu + ">(rec);\n"
        "  const long long c256_ = mix_centre(mix_code<" + gu + ">(rec));\n"
    )
    srow_ln = "  const _Float16* srow = (const _Float16*)(rec + SOFF);\n"
    assert srow_ln in tail, name
    tail = tail.replace(srow_ln, epi_meta + srow_ln, 1)
    lam = (hoist +
           "  auto dec_ = [&](auto cdc_) {\n"
           "    constexpr int CD = decltype(cdc_)::value;\n"
           "    const PlanM<CD> P(lane);\n"
           + mid.rstrip() + "\n  };\n"
           "  switch (mix_code<" + gu + ">(rec)) {\n" + "".join(
               f"    case {IDX0 + i}: dec_(MixIC<{IDX0 + i}>{{}}); break;\n" for i in range(len(CODES)))
           + "    default: __builtin_trap();\n  }\n"
           + tail)
    return src[:t] + head + pre + lam + "}" + src[k:]


def mix_epi_def(src, name):
    t, b, k = fn_span(src, name)
    fn = src[t:k]
    sig_end = b - t - 2  # ')' before ' {'
    assert fn[sig_end] == ")", name
    fn = fn[:sig_end] + ", const float ku_, const long long c256_" + fn[sig_end:]
    fn = fn.replace("C256", "c256_").replace("KUNIT", "ku_")
    return src[:t] + fn + src[k:]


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
    first = src.index("\n") + 1
    return (f"// GENERATED by tools/gen_tqdmix.py from {gen} -- do not edit. FITQ-I2: the generic-by-code tqd expert "
            "bodies for FITQ's mixed-code tier (tag 5;\n// FITQ by Morrowmake, Apache-2.0; docs/FITQ-IMPORT.md). "
            "The t4 file's text with the code / unit / centre / stride read per record.\n" + src[first:])


def main():
    jobs = [("tqd4.hip", "tqdmix.hip", ["body", "body_pf"], ["epi"]),
            ("tqd4_back.hip", "tqdmix_back.hip", ["t4b_body", "t4h_pf", "t4i_dn_pf", "t4i_gu_n2"],
             ["epi", "epi_l", "t4i_epi_l"])]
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
