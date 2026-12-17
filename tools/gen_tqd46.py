#!/usr/bin/env python3
"""Specialized `{t4, t6}`-only expert bodies (`tqd46.hip` and `tqd46_back.hip`) derived from
`tqd4.hip` and `tqd4_back.hip` (FITQ by Morrowmake, Apache-2.0).

Both `t4` (`Q3F2`, idx 4) and `t6` (`Q3F4`, idx 6) belong to the identical `Q3` coarse family with
`NL = 3` 32-bit loads per k-tile and `D = 8` pipeline depth. Eliminating `t3`/`t3p5`/`t5` (`NL =
4..6`), `MIX_PLAN` constant-table loads, and 5-way K-loop code duplication restores `tqd4`-grade
VGPR count, wave occupancy (occ 10 vs tqdmix's occ 8), and ~2x smaller `.hsaco` I-cache footprint.

Also reads `meta = (const char*)recs[slot + 2]` and derives `WOFF`/`SOFF` from `meta` so both
fixed-stride `TqdMix` and compact variable-stride VRAM slabs work with zero kernel ABI change.

  python3 tools/gen_tqd46.py          (write)
  python3 tools/gen_tqd46.py --check  (fail if stale)
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HIP = os.path.join(os.path.dirname(HERE), "crates", "saber-kernels", "hip")


def t46_lib():
    return """// ---- Specialized {t4, t6} decode (zero MIX_PLAN loads, NL=3, D=8, compact xptr-aware) ----
struct Plan46 {
  u32 off[3], sh[2], ka[2], kb[2], kc[2];
  __device__ __forceinline__ Plan46(int lane, bool is_t6) {
    const int n = lane & 15, h = lane >> 4;
    off[0] = (u32)((n + 15) % 16) * 4u;
    off[1] = (u32)n * 4u;
    off[2] = is_t6 ? (u32)(16 + 2 * n + h) * 4u : (u32)(16 + n) * 4u;
    sh[0] = h ? 8u : 24u;
    sh[1] = h ? 0u : 16u;
    ka[0] = q3k0(2 * h); ka[1] = q3k0(2 * h + 1);
    kb[0] = q3k1(2 * h); kb[1] = q3k1(2 * h + 1);
    kc[0] = (u32)((4 * h - 2) & 31); kc[1] = (u32)((4 * h) & 31);
#pragma unroll
    for (int i = 0; i < 3; i++) asm volatile("" : "+v"(off[i]));
#pragma unroll
    for (int j = 0; j < 2; j++) {
      asm volatile("" : "+v"(sh[j])); asm volatile("" : "+v"(ka[j]));
      asm volatile("" : "+v"(kb[j])); asm volatile("" : "+v"(kc[j]));
    }
  }
};
__device__ __forceinline__ void ldw46(__amdgpu_buffer_rsrc_t rs, int soff, const Plan46& P, u32 (&w)[3]) {
#pragma unroll
  for (int i = 0; i < 3; i++) w[i] = __builtin_amdgcn_raw_buffer_load_b32(rs, (int)P.off[i], soff, 0);
}
__device__ __forceinline__ v2i frag46(const u32 (&w)[3], const Plan46& P, bool is_t6) {
  v2i r;
  if (is_t6) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const u32 x = __builtin_amdgcn_alignbit(w[0], w[1], P.sh[j]);
      const u32 A = x * P.ka[j], B = x * P.kb[j];
      const u32 c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const u32 f = (w[2] >> (4u * j)) & 0x0F0F0F0Fu;
      r[j] = (int)((c << 2) + f * 3u);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const u32 x = __builtin_amdgcn_alignbit(w[0], w[1], P.sh[j]);
      const u32 A = x * P.ka[j], B = x * P.kb[j];
      const u32 c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const u32 f4 = __builtin_amdgcn_alignbit(w[2], w[2], P.kc[j]) & 0x0C0C0C0Cu;
      r[j] = (int)(c + f4);
    }
  }
  return r;
}
template <bool GU>
__device__ __forceinline__ bool m46_is_t6(const char* meta) {
  const u32 c = *(const u32*)(meta + 12u);
  const int cd = __builtin_amdgcn_readfirstlane((int)(GU ? (c & 0xFFu) : ((c >> 8) & 0xFFu)));
  if (cd != 4 && cd != 6) __builtin_trap();
  return cd == 6;
}
template <bool GU>
__device__ __forceinline__ float m46_ku(const char* meta) {
  const u32 u = *(const u32*)(meta + (GU ? 16u : 20u));
  return __uint_as_float((u32)__builtin_amdgcn_readfirstlane((int)u)) * (1.0f / 256.0f);
}
template <bool GU>
__device__ __forceinline__ u32 m46_woff(const char* rec, const char* meta) {
  if constexpr (GU) return 0u;
  return (u32)__builtin_amdgcn_readfirstlane((int)((size_t)(meta - rec) + 256u));
}
template <bool GU>
__device__ __forceinline__ u32 m46_soff(const char* rec, const char* meta) {
  if constexpr (GU) return (u32)__builtin_amdgcn_readfirstlane((int)((size_t)(meta - rec) - 1024u));
  const u32 r2 = (u32)__builtin_amdgcn_readfirstlane((int)(*(const u32*)(meta + 8u)));
  if (r2 & 0x80000000u) {
    const u32 dw = (u32)__builtin_amdgcn_readfirstlane((int)(*(const u32*)(meta + 28u)));
    return (u32)__builtin_amdgcn_readfirstlane((int)((size_t)(meta - rec) + 256u + (size_t)dw * 8192u));
  }
  return 1180928u;
}
// ---- end tqd46 ----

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
    return t, b, k


EPI_CALL = re.compile(r"(\b(?:t4i_epi_l|epi_l|epi)\([^;]*?)\);")


def t46_body(src, name):
    t, b, k = fn_span(src, name)
    fn = src[t:k]
    head, body = fn[:b - t + 1], fn[b - t + 1:-1]
    gu = "WOFF == 0u"

    m_rec = re.search(r"  const char\* rec = \(const char\*\)recs\[([^\]]+)\];\n", body)
    assert m_rec, f"{name}: missing rec_ln"
    idx_expr = m_rec.group(1)
    inject = (
        m_rec.group(0)
        + f"  const char* meta_ = (const char*)recs[({idx_expr}) + 2];\n"
        + f"  const bool is_t6_ = m46_is_t6<{gu}>(meta_);\n"
        + "  const int tb_ = is_t6_ ? 192 : 128;\n"
        + f"  const u32 woff_ = m46_woff<{gu}>(rec, meta_);\n"
    )
    body = body[:m_rec.start()] + inject + body[m_rec.end():]
    pl = "  const Plan4 P(lane);\n"
    assert body.count(pl) == 1, name
    body = body.replace(pl, "  const Plan46 P(lane, is_t6_);\n", 1)
    body = body.replace("rec + WOFF +", "rec + woff_ +")
    body = body.replace("ldw4(", "ldw46(")
    body = re.sub(r"frag4\(([^)]+),\s*P\)", r"frag46(\1, P, is_t6_)", body)

    out = []
    for ln in body.split("\n"):
        if "ldw46(" in ln or "RSRC(" in ln:
            ln = ln.replace(" * 128", " * tb_")
        out.append(ln)
    body = "\n".join(out)

    srow_ln = "  const _Float16* srow = (const _Float16*)(rec + SOFF);\n"
    assert srow_ln in body, name
    epi_meta = (
        f"  const float ku_ = m46_ku<{gu}>(meta_);\n"
        f"  const long long c256_ = m46_is_t6<{gu}>(meta_) ? 28800ll : 7296ll;\n"
        f"  const _Float16* srow = (const _Float16*)(rec + m46_soff<{gu}>(rec, meta_));\n"
    )
    body = body.replace(srow_ln, epi_meta, 1)
    body = EPI_CALL.sub(r"\1, ku_, c256_);", body)
    return src[:t] + head + body + "}" + src[k:]


def t46_epi_def(src, name):
    t, b, k = fn_span(src, name)
    fn = src[t:k]
    sig_end = b - t - 2
    assert fn[sig_end] == ")", name
    fn = fn[:sig_end] + ", const float ku_, const long long c256_" + fn[sig_end:]
    fn = fn.replace("C256", "c256_").replace("KUNIT", "ku_")
    return src[:t] + fn + src[k:]


def derive(src, bodies, epis, gen):
    src = src.replace("#define C256 7296\n", "")
    src = re.sub(r"// the t4 unit[^\n]*\n#define KUNIT [^\n]*\n", "", src)
    assert "#define KUNIT" not in src and "#define C256" not in src
    src = src.replace("__device__ __forceinline__ v8i mmaq(", t46_lib() + "__device__ __forceinline__ v8i mmaq(", 1)
    for e in epis:
        src = t46_epi_def(src, e)
    for b in bodies:
        src = t46_body(src, b)
    n1, n2 = src.count("0u, 524288u"), src.count("525568u, 787712u")
    src = src.replace("525568u, 787712u", "787712u, 1180928u").replace("0u, 524288u", "0u, 786432u")
    assert n1 and n2 and "524288u" not in src and "525568u" not in src
    assert "C256" not in src.replace("c256", "") and "KUNIT" not in src
    first = src.index("\n") + 1
    return (
        f"// GENERATED by tools/gen_tqd46.py from {gen} -- do not edit. Specialized {{t4, t6}} expert\n"
        "// bodies (FITQ by Morrowmake, Apache-2.0): zero MIX_PLAN loads, NL=3, D=8, compact xptr-aware.\n"
        + src[first:]
    )


def main():
    jobs = [
        ("tqd4.hip", "tqd46.hip", ["body", "body_pf"], ["epi"]),
        ("tqd4_back.hip", "tqd46_back.hip", ["t4b_body", "t4h_pf", "t4i_dn_pf", "t4i_gu_n2"],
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
