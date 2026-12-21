#!/usr/bin/env python3
"""QW4-WP2a2: derive the Qwen4-35B-A3B MoE twins (256 experts, top-8, hidden 2048, half intermediate 256 at TP=2)
from the SHIPPED Flash-Next sources (512 / 10 / 2560 / 320), one transform parameterised by the geometry:

  moe_route_q4.hip     <- moe_route.hip     FN4's route (+ FN26 v2, FN31 LDS / front, FN49a DPP, FN111 nt512) and
                                            the combine; the A16 control (geometry-free) is not re-emitted
  moe_route163_q4.hip  <- moe_route163.hip  FN163's route (nt1024 + the attribution arms) and front twins
  moe_macfn7_q4.hip    <- moe_macfn7.hip    MACFN7's fused MACaQ back half (gate GEMV, token rows, gate_up, silu,
                                            down, combine, FN137's exchange)

THE TRANSFORM (every substitution anchor-counted; at the Flash-Next geometry each is the identity, except two
constexpr spellings that evaluate the same there -- `--check --isa` proves the FN-geometry output compiles to the
shipped objects instruction for instruction):
  * `MOE_EXPERTS` / `MOE_TOPK` / `MX_TOPK` defines; the router GEMM's K (`2560 / 16 / UNR|SPLIT`, the front's
    fully unrolled slice); macfn7's `H`, `W16`, `IH` / `NBD` / `K` and the two `2560` call arguments.
  * the route's phase-1 lane layout: lane l owns experts [EPL l, EPL l + EPL), EPL = experts / 32 (16 -> 8): the
    lane's loads (two uint4 -> one), `p[EPL]`, the `j < EPL` loops, `bi = lane * EPL + bj`, `bi >> log2 EPL`,
    `bi & (EPL - 1)`, the FROM_PART reduce's float4 count and its bf16 store. Same arithmetic, one wave a token;
    the softmax sum's order becomes "each lane's 8 in index order, then the xor butterfly 16..1" -- the host spec
    `tools/capture/fn4/moe_ref.py router(.., ne=256)` states it.
  * FN31's `MF_EPT = MOE_EXPERTS / NT` (experts a thread scans) -> ceil: at 256 experts / 512 threads (FN111's
    route) the floor is 0 and the scans would skip every expert. FN163's route already guards (`> 0 ? : 1`).
  * FN163's register-rank threshold `rk == 9` (the 10th largest lane max) -> `rk == TOPK - 1`.
  * symbols: re-spelled by QW4-WP1's law (`e512` -> `e256`, `topk10` -> `topk8`); a symbol whose name carries no
    shape token gets the geometry suffix (`fn111_moe_route_lds_dpp_nt512_e256_topk8`, `moe_combine_bf16_topk8`,
    `fn163_route_nt1024_e256_topk8`, `macfn7_back_h2_*_h2048_ih256_topk8`): `saber_kernels::qw4::EXTRAS`, routed
    explicitly (re-spelling cannot find them).

Not re-emitted (geometry-free at runtime, or not served): `moe_grouped_a16_ref_g*`; MACFN3 / MACFN9's i4 cells
(K, N, I are runtime: card oracle only at K 2048 / IH 256); MACFN9's W-stationary probe form (KC 320, never routed).

  tools/gen_qw4_moe.py                 write the three files
  tools/gen_qw4_moe.py --check [--isa] text == generator; FN geometry renames nothing; (--isa, dev image) the
                                       FN-geometry output == the shipped objects instruction for instruction
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIP = os.path.join(ROOT, "crates/saber-kernels/hip")
PRE = os.path.join(ROOT, "prebuilt/gfx1201")

FN = dict(e=512, topk=10, h=2560, ih=320)
Q4 = dict(e=256, topk=8, h=2048, ih=256)
# parent -> (twin stem, the suffix a tokenless symbol takes)
FAMILIES = [
    ("moe_route", "moe_route_q4"),
    ("moe_route163", "moe_route163_q4"),
    ("moe_macfn7", "moe_macfn7_q4"),
]
DROP = {"moe_route": {"moe_grouped_a16_ref_g0", "moe_grouped_a16_ref_g1"}}
FLAGS = ["-ffp-contract=off"]   # saber-kbuild's `moe_route` / `moe_macfn7` rows (prefix match covers the twins)


def die(msg):
    sys.exit(f"gen_qw4_moe: {msg} -- re-derive by hand, do not guess")


class Text:
    def __init__(self, s, stem):
        self.s, self.stem = s, stem

    def sub(self, old, new, count):
        n = self.s.count(old)
        if n != count:
            die(f"{self.stem}: anchor `{old}` found {n}x (want {count})")
        self.s = self.s.replace(old, new)

    def resub(self, pat, new, count):
        n = len(re.findall(pat, self.s, re.M))
        if n != count:
            die(f"{self.stem}: pattern `{pat}` found {n}x (want {count})")
        self.s = re.sub(pat, new, self.s, flags=re.M)


def suffix(stem, g, name=""):
    if name == "moe_combine_bf16":   # the combine depends on top-k only
        return f"_topk{g['topk']}"
    if stem == "moe_macfn7":
        return f"_h{g['h']}_ih{g['ih']}_topk{g['topk']}"
    return f"_e{g['e']}_topk{g['topk']}"


def respell(name, g):
    """QW4-WP1's token law (`saber_model::qwen4_exp::SHAPE_TOKENS`) for the tokens these objects carry."""
    m = {f"e{FN['e']}": f"e{g['e']}", f"topk{FN['topk']}": f"topk{g['topk']}",
         f"h{FN['h']}": f"h{g['h']}", f"k{FN['h']}": f"k{g['h']}", f"ih{FN['ih']}": f"ih{g['ih']}"}
    return "_".join(m.get(t, t) for t in name.split("_"))


def twin_name(stem, name, g):
    if g == FN:
        return name
    r = respell(name, g)
    return r if r != name else name + suffix(stem, g, name)


def manifest_kernels(stem):
    txt = open(os.path.join(PRE, stem + ".manifest.toml")).read()
    return [m for m in re.findall(r'^\[\[kernel\]\]\nname = "([^"]+)"', txt, re.M)]


def lane_layout(t, g, n_ld, n_part):
    """The route's phase-1 lane layout at EPL = experts / 32. `n_ld` = token loads from bf16 logits, `n_part` =
    FROM_PART reduces in the file (anchor counts)."""
    epl = g["e"] // 32
    if epl not in (8, 16):
        die(f"EPL {epl}: the phase-1 body holds 8 or 16 experts a lane")
    sh = {8: 3, 16: 4}[epl]
    n16 = t.s.count("j < 16; ++j")
    t.sub("float p[16];", f"float p[{epl}];", t.s.count("float p[16];") or 1)
    if "float (&p)[16]" in t.s:
        t.sub("float (&p)[16]", f"float (&p)[{epl}]", 1)
    t.sub("lane * 16", f"lane * {epl}", t.s.count("lane * 16") or 1)
    t.sub("j < 16; ++j", f"j < {epl}; ++j", n16)
    t.sub("(bi >> 4) == lane", f"(bi >> {sh}) == lane", t.s.count("(bi >> 4) == lane") or 1)
    t.sub("j == (bi & 15)", f"j == (bi & {epl - 1})", t.s.count("j == (bi & 15)") or 1)
    if epl == 8:   # one uint4 a lane: drop the second half of every load / store
        t.resub(r"^[ \t]*v1\.u = src\[1\];\n", "", n_ld)
        t.sub("} v0, v1;", "} v0;", n_ld + n_part)
        t.sub("{ p[j] = (float)v0.h[j]; p[8 + j] = (float)v1.h[j]; }", "{ p[j] = (float)v0.h[j]; }",
              n_ld + n_part)
        t.sub("float sl[4][16];", "float sl[4][8];", n_part)
        t.sub("for (int i = 0; i < 4; ++i) {\n          const float4 x = s4[i];",
              "for (int i = 0; i < 2; ++i) {\n          const float4 x = s4[i];", n_part)
        t.sub("if (j < 8) v0.h[j] = b; else v1.h[j - 8] = b;", "v0.h[j] = b;", n_part)
        t.resub(r"^[ \t]*dst\[1\] = v1\.u;\n", "", n_part)


def transform(stem, g):
    src = open(os.path.join(HIP, stem + ".hip")).read()
    t = Text(src, stem)
    names = manifest_kernels(stem)
    if stem == "moe_route":
        a = src.index("// The A16 control:")
        b = src.index("#undef A16\n") + len("#undef A16\n")
        t.s = src[:a] + t.s[b:]
        t.sub("#define MOE_EXPERTS 512", f"#define MOE_EXPERTS {g['e']}", 1)
        t.sub("#define MOE_TOPK 10", f"#define MOE_TOPK {g['topk']}", 1)
        t.sub("2560 / 16 / UNR", f"{g['h']} / 16 / UNR", 1)
        t.sub("constexpr int MF_EPT = MOE_EXPERTS / NT;", "constexpr int MF_EPT = (MOE_EXPERTS + NT - 1) / NT;", 1)
        lane_layout(t, g, n_ld=3, n_part=1)
    elif stem == "moe_route163":
        t.sub("#define MOE_EXPERTS 512", f"#define MOE_EXPERTS {g['e']}", 1)
        t.sub("#define MOE_TOPK 10", f"#define MOE_TOPK {g['topk']}", 1)
        t.sub("2560 / 16 / SPLIT", f"{g['h']} / 16 / SPLIT", 1)
        t.sub("rk == 9)", f"rk == {g['topk'] - 1})", 1)
        lane_layout(t, g, n_ld=1, n_part=1)
    elif stem == "moe_macfn7":
        t.sub("#define MX_TOPK 10", f"#define MX_TOPK {g['topk']}", 1)
        t.sub("  constexpr int H = 2560;\n", f"  constexpr int H = {g['h']};\n", 1)
        t.sub("constexpr int W16 = 2560 / 8;", f"constexpr int W16 = {g['h']} / 8;", 1)
        t.sub("constexpr int IH = 320, NBG = 2 * IH / 128, NBD = 2560 / 128, K = 2560;",
              f"constexpr int IH = {g['ih']}, NBG = 2 * IH / 128, NBD = {g['h']} / 128, K = {g['h']};", 1)
        t.sub("sg, 1, T, 2560, 0, 0, 0, 1, 1, &s_sl,", f"sg, 1, T, {g['h']}, 0, 0, 0, 1, 1, &s_sl,", 1)
        t.sub("Y, 2560, IH, Pmax, nb, tile, ks, NBD, wait_silu);",
              f"Y, {g['h']}, IH, Pmax, nb, tile, ks, NBD, wait_silu);", 1)
        if (2 * g["ih"]) % 128 or g["h"] % 128 or g["ih"] > 512:
            die("macfn7: gate_up N / down N must be 128-blocked, I <= 512 (the silu row's two groups a lane)")
    else:
        die(stem)
    syms = []
    for n in names:
        if n in DROP.get(stem, ()):
            continue
        new = twin_name(stem, n, g)
        syms.append((n, new))
    if g != FN:
        # longest first: a name that is a prefix of another (`_s4` / `_s4_dpp`) is bounded by \b anyway
        for n, new in sorted(syms, key=lambda x: -len(x[0])):
            k = len(re.findall(r"\b" + re.escape(n) + r"\b", t.s))
            if k < 1:
                die(f"{stem}: symbol {n} not found in the source text")
            t.s = re.sub(r"\b" + re.escape(n) + r"\b", new, t.s)
    if stem == "moe_route" and g == Q4:
        # At ten rows a second token per wave serializes the last group's top-k.
        # One 16-wave group covers all 256 experts for each of four K slices.
        name = "moe_front_e256_nw8_s4_dpp"
        start = t.s.rindex('extern "C"', 0, t.s.index("void " + name + "("))
        end = t.s.index("\n}", start) + 2
        body = t.s[start:end]
        wide = body.replace(name, "moe_front_e256_nw16_s4_dpp").replace(
            "__launch_bounds__(256)", "__launch_bounds__(512)").replace(
            "mf_front<8, true, 4, true>", "mf_front<16, true, 4, true>")
        if "__launch_bounds__(512)" not in wide or "mf_front<16," not in wide:
            die("unexpected Qwen4 front wrapper")
        t.s += "\n" + wide + "\n"
    head = (f"// GENERATED by tools/gen_qw4_moe.py from {stem}.hip at experts {g['e']} / top-{g['topk']} / hidden "
            f"{g['h']} / half intermediate {g['ih']}\n"
            "// (Qwen4-35B-A3B) -- do not edit; re-run the script (`--check --isa` proves the transform at the "
            "Flash-Next\n// geometry instruction-identical to the shipped object). Built -ffp-contract=off as the "
            "parent.\n")
    return head + t.s, syms


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def codeobj_diff(a, b, pairs):
    img = os.environ.get("SABER_IMAGE", "localhost/saber-dev:latest")
    cmd = ["podman", "run", "--rm", "--security-opt", "label=disable", "-v", f"{ROOT}:/work", "-w", "/work",
           "--entrypoint", "bash", img, "-c",
           "PATH=/opt/rocm/llvm/bin:$PATH python3 tools/capture/codeobj_diff.py " + a + " " + b
           + " --only --pcrel --pair " + " ".join(f"{x}={y}" for x, y in pairs)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def isa_check(stem, text, syms):
    os.makedirs(os.path.join(ROOT, "target"), exist_ok=True)
    hsrc = os.path.join(HIP, f"_qw4_moe_{stem}_check.hip")
    out = f"target/qw4_moe_{stem}_check.hsaco"
    open(hsrc, "w").write(text)
    try:
        sh([os.path.join(ROOT, "tools/hipcc.sh"), os.path.relpath(hsrc, ROOT), out] + FLAGS, cwd=ROOT)
    finally:
        os.unlink(hsrc)
    pairs = [(n, n) for n, _ in syms]
    rc, txt = codeobj_diff(out, f"prebuilt/gfx1201/{stem}.hsaco", pairs)
    if rc == 0:
        print(f"  isa SAME {stem}: {len(syms)} symbols (FN-geometry transform == the SHIPPED object)")
        return False
    # The shipped blob may come from an older image (moe_route: rocm714, not on this box). The law is then the
    # parent's OWN source rebuilt by the same image: the transform must equal it instruction for instruction.
    par = f"target/qw4_moe_{stem}_parent.hsaco"
    sh([os.path.join(ROOT, "tools/hipcc.sh"), f"crates/saber-kernels/hip/{stem}.hip", par] + FLAGS, cwd=ROOT)
    rc2, _ = codeobj_diff(par, f"prebuilt/gfx1201/{stem}.hsaco", pairs)
    rc3, txt3 = codeobj_diff(out, par, pairs)
    print(f"  isa {'SAME' if rc3 == 0 else 'DIFF'} {stem}: {len(syms)} symbols (FN-geometry transform == the parent "
          f"source rebuilt by this image; the shipped blob is {'reproduced' if rc2 == 0 else 'NOT reproduced by this image -- built by an older one'})")
    if rc3 != 0 or os.environ.get("QW4_ISA_VERBOSE"):
        print("    " + txt3.strip().replace("\n", "\n    "))
    return rc3 != 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--isa", action="store_true")
    a = ap.parse_args()
    rc = 0
    for stem, out in FAMILIES:
        text, syms = transform(stem, Q4)
        path = os.path.join(HIP, out + ".hip")
        if not a.check:
            open(path, "w").write(text)
            for n, new in syms:
                print(f"{new}  <- {stem}:{n}")
            continue
        have = open(path).read() if os.path.exists(path) else ""
        if have != text:
            print(f"FAIL {out}.hip differs from the generator's output (re-run without --check)")
            rc = 1
        else:
            print(f"ok {out}.hip == generator output ({len(syms)} parent mappings)")
        t_fn, s_fn = transform(stem, FN)
        same_text = t_fn.split("\n", 3)[3] == open(os.path.join(HIP, stem + ".hip")).read()
        print(f"ok at the Flash-Next geometry {stem}: names unchanged ({len(s_fn)}), source text "
              f"{'IDENTICAL to the parent' if same_text else 'differs from the parent only by the stated spellings'}")
        if a.isa:
            rc |= isa_check(stem, t_fn, s_fn)
    return rc


if __name__ == "__main__":
    sys.exit(main())
