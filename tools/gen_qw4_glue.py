#!/usr/bin/env python3
"""QW4-WP2a3: derive crates/saber-kernels/hip/flashnext_{glue,draft}_h2048.hip (code objects `flashnext_glue_h2048`,
`flashnext_draft_h2048`) -- the Flash-Next glue / PLE / MTP / draft / couple / ahead kernels whose bodies carry the hidden size, at
another hidden (Qwen4-35B-A3B: H 2048, the HC stream W = 4 H = 8192, the PLE table row 16 x 128 = H).

The five parents pin H by a `#define` (and, in the PLE grouped norm, by its derived literals). This script
reads each parent's source, re-spells ONLY those H-shaped lines at the new H (every substitution is
anchored and counted), keeps the parent's helpers, and keeps the kernels whose code depends on H --
the TWIN SET of each parent below -- renamed `<parent>_h<H>`. The other kernels of each parent do not
depend on H (proved by `--check --isa`, step 3) and are NOT re-emitted: a Qwen4 boot launches the
parent's. Each parent's block sits in its own namespace (`qw4_<parent>`), so helper names never collide;
an `extern "C"` function in a namespace keeps its unmangled name.

TWO objects, by translation-unit compatibility (FN86c's law: a shared inline helper is re-lowered by IPSCCP
from its callers' argument values): `flashnext_glue_h<H>` = the glue's twins ALONE (its `__shfl_xor` calls
take the default width; co-compiled with the draft's width-32 calls, the draft twins' butterflies lost the
folded width -- measured, 1-3 instructions a kernel), `flashnext_draft_h<H>` = draft + couple + ahead +
ahead3 (every shuffle at width 32, as in each parent's own TU).

  parent              H-shaped lines                                        twins (`_h<H>`)
  flashnext_glue      FG_H; the PLE grouped norm's chunks H / 256, its       fn_ple_gate_x, fn_ple_gate_combine,
                      1 / H mean and 1 / sqrt(H) gate scale; fn_mtp_norms'   fn_ple_conv, fn_ple_rows_fp8,
                      embedding norm (the 2,560 = 2,048 + 512 tail form ->   fn_mtp_norms, fn_mtp_add
                      the generic chunked row norm at H % 2048 == 0)
  flashnext_draft     FN22_H, FN33_K (int2 head groups H / 128, a quarter    fn_draft_{pack,select,x_gather,
                      H / 512), FN86D_NG                                     head_int2_quant,wgather},
                                                                             fn86_draft_xg_sum_q8[_rc],
                                                                             fn86_draft_argmax_cand_pack[_rc]
  flashnext_couple    FNC_H                                                  fn_couple_acp, fn_couple_select
  flashnext_ahead     FN119A_H (the twin needs none of flashnext_dstep)     fn119a_emb
  flashnext_ahead3    FN119D_H                                               fn119d_vemb

`--check`:
  1. the committed objects' sources == this script's output at H 2048 (text);
  2. the transform at H 2560 re-spells nothing (each parent's text comes back byte for byte);
  3. with `--isa` (the dev image): every parent's committed source is compiled AS IS with the same image
     (the BASELINE: the shipped parent blobs predate the ROCm 10.1 compiler -- `flashnext_glue` / `_draft`
     were built under 7.14, an image no longer on the box, and the plain source rebuilt today is not their
     ISA, so the transform is proved against the source compiled by the same compiler, and the twins'
     BYTES are proved against the shipped blobs on the card: tools/capture/qw4wp2a3/glue_oracle.py);
     (a) the emitted object at H 2560 compiles every twin instruction-identical to its parent in the
     baseline; (b) each parent's whole source re-spelled at H 2048 differs from the baseline in EXACTLY the
     twin set, every other kernel instruction-identical -- so the twin set is complete and the dropped
     kernels are the parents' code at Qwen4's H. No shipped object or parent source changes.

Usage: tools/gen_qw4_glue.py [--hidden 2048] [--check [--isa]]
"""
import argparse
import math
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIP = os.path.join(ROOT, "crates/saber-kernels/hip")
FN_H = 2560


def sqrt_lit(h):
    s = "%.17g" % math.sqrt(h)
    assert float(s) == math.sqrt(h), h
    return s


def subs_glue(h):
    nc = h // 256
    assert h % 256 == 0
    out = [
        ("#define FG_H 2560             // hidden per stream", f"#define FG_H {h}             // hidden per stream", 1),
        ("#define FG_W (FG_H * FG_S)    // 10,240", f"#define FG_W (FG_H * FG_S)    // {4 * h:,}", 1),
        ("fg_wave_rr(const float v[10][8])", f"fg_wave_rr(const float v[{nc}][8])", 1),
        ("  float v[10][8];\n", f"  float v[{nc}][8];\n", 1),
        ("c < 10;", f"c < {nc};", 8),
        ("return rsqrt_exact(ss / 2560.f + FG_EPS);", f"return rsqrt_exact(ss / {h}.f + FG_EPS);", 1),
        ("bf(g * (float)(1.0 / 50.596442562694072));   // 1 / sqrt(2560)",
         f"bf(g * (float)(1.0 / {sqrt_lit(h)}));   // 1 / sqrt({h})", 1),
    ]
    if h != FN_H:
        assert h % 2048 == 0 and h // 2048 <= 5, h   # fg_row_norm's chunks (FG_MAXC 5)
        out.append(("    fg_row_norm_2560(emb + (long)row * FG_H, we, emb_n + (long)row * FG_H);",
                    "    fg_row_norm(emb + (long)row * FG_H, we, emb_n + (long)row * FG_H, FG_H);", 1))
    return out


def subs_draft(h):
    assert h % 512 == 0
    return [
        ("#define FN22_H 2560", f"#define FN22_H {h}", 1),
        ("#define FN33_K 2560", f"#define FN33_K {h}", 1),
        ("#define FN33_NQG (FN33_Q / FN33_G)   // groups per quarter: 5",
         f"#define FN33_NQG (FN33_Q / FN33_G)   // groups per quarter: {h // 512}", 1),
        ("#define FN33_NG (FN33_K / FN33_G)    // 20", f"#define FN33_NG (FN33_K / FN33_G)    // {h // 128}", 1),
        ("#define FN86D_NG 20      // FN33_NG: 128-groups of a 2,560 row",
         f"#define FN86D_NG {h // 128}      // FN33_NG: 128-groups of a {h:,} row", 1),
    ]


PARENTS = {
    "flashnext_glue": (subs_glue, ["fn_ple_gate_x", "fn_ple_gate_combine", "fn_ple_conv", "fn_ple_rows_fp8",
                                   "fn_mtp_norms", "fn_mtp_add"]),
    "flashnext_draft": (subs_draft, ["fn_draft_pack", "fn_draft_select", "fn_draft_x_gather",
                                     "fn_draft_head_int2_quant", "fn_draft_wgather", "fn86_draft_xg_sum_q8",
                                     "fn86_draft_xg_sum_q8_rc", "fn86_draft_argmax_cand_pack",
                                     "fn86_draft_argmax_cand_pack_rc"]),
    "flashnext_couple": (lambda h: [("#define FNC_H 2560", f"#define FNC_H {h}", 1)],
                         ["fn_couple_acp", "fn_couple_select"]),
    "flashnext_ahead": (lambda h: [("#define FN119A_H 2560", f"#define FN119A_H {h}", 1)], ["fn119a_emb"]),
    "flashnext_ahead3": (lambda h: [("#define FN119D_H 2560", f"#define FN119D_H {h}", 1)], ["fn119d_vemb"]),
}

KERNEL = re.compile(r'^extern "C" __global__ __launch_bounds__\([^)]*\) void (\w+)\(.*?^\}\n', re.S | re.M)
INCLUDE = re.compile(r'^#include [<"]([^>"]+)[>"]\n', re.M)


def twin_name(parent, h):
    return f"{parent}_h{h}"


def respelled(stem, h):
    """The parent's whole source with its H-shaped lines re-spelled at `h` (anchored, counted)."""
    text = open(os.path.join(HIP, stem + ".hip")).read()
    for old, new, n in PARENTS[stem][0](h):
        got = text.count(old)
        assert got == n, f"{stem}: {old!r} occurs {got} times, expected {n}"
        text = text.replace(old, new)
    return text


def block(stem, h):
    """One parent's namespace block at `h`: helpers + the twin kernels renamed; returns (incs, text, syms)."""
    text = respelled(stem, h)
    twins = PARENTS[stem][1]
    found = [m.group(1) for m in KERNEL.finditer(text)]
    missing = [t for t in twins if t not in found]
    assert not missing, f"{stem}: twins not found {missing}"
    syms = []

    def keep(m):
        name = m.group(1)
        if name not in twins:
            return ""
        new = twin_name(name, h)
        body = m.group(0)
        assert body.count(name + "(") == 1, name
        syms.append((stem, name, new))
        return body.replace(name + "(", new + "(")

    text = KERNEL.sub(keep, text)
    incs = INCLUDE.findall(text)
    text = INCLUDE.sub("", text)
    # flashnext_ahead's twin needs nothing of the included flashnext_dstep (its walk / sampler stay the parent's)
    incs = [i for i in incs if not i.endswith(".hip")]
    for i in ("hip/hip_runtime.h", "stdint.h"):
        if stem == "flashnext_ahead" and i not in incs:
            incs.append(i)
    text = re.sub(r"\n{3,}", "\n\n", text).strip("\n")
    return incs, f"// ---- {stem}.hip at H {h}\nnamespace qw4_{stem} {{\n{text}\n}}  // namespace qw4_{stem}", syms


OBJECTS = {"flashnext_glue": ["flashnext_glue"],
           "flashnext_draft": ["flashnext_draft", "flashnext_couple", "flashnext_ahead", "flashnext_ahead3"]}


def emit(h, obj):
    incs, blocks, syms = [], [], []
    for stem in OBJECTS[obj]:
        i, b, s = block(stem, h)
        incs += [x for x in i if x not in incs]
        blocks.append(b)
        syms += s
    head = [
        f"// GENERATED by tools/gen_qw4_glue.py --hidden {h} from {', '.join(p + '.hip' for p in OBJECTS[obj])}",
        "// -- do not edit; re-run the script (`--check` diffs it, `--check --isa` proves the transform at H 2560",
        "// instruction-identical to the shipped parents and the twin set complete at this H).",
        "//",
        f"// QW4-WP2a3: the Flash-Next glue / PLE / MTP / draft / couple / ahead kernels that carry the hidden size,",
        f"// at H {h} (Qwen4-35B-A3B: HC stream {4 * h:,}, PLE row 16 x {h // 16}). Symbols = the parents' + `_h{h}`;",
        "// every other kernel of the parents is H-free and stays the parent's. Built with -ffp-contract=off",
        "// (saber-kbuild's flashnext_glue row; every parent's flag).",
    ]
    text = "\n".join(head) + "\n" + "".join(f"#include <{i}>\n" for i in incs) + "\n" + "\n\n".join(blocks) + "\n"
    return text, syms


def out_path(h, obj):
    return os.path.join(HIP, f"{obj}_h{h}.hip")


def sh(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=ROOT).stdout


def compile_(src_text, tag):
    os.makedirs(os.path.join(ROOT, "target"), exist_ok=True)
    hsrc = os.path.join(HIP, f"_qw4_glue_{tag}_check.hip")
    out = f"target/qw4_glue_{tag}_check.hsaco"
    open(hsrc, "w").write(src_text)
    try:
        sh([os.path.join(ROOT, "tools/hipcc.sh"), os.path.relpath(hsrc, ROOT), out, "-ffp-contract=off"])
    finally:
        os.unlink(hsrc)
    return out


def codeobj_diff(a, b, pairs=None):
    img = os.environ.get("SABER_IMAGE", "localhost/saber-dev:latest")
    tail = (" --only --pcrel --pair " + " ".join(f"{x}={y}" for x, y in pairs)) if pairs else " --pcrel"
    cmd = ["podman", "run", "--rm", "--security-opt", "label=disable", "-v", f"{ROOT}:/work", "-w", "/work",
           "--entrypoint", "bash", img, "-c",
           "PATH=/opt/rocm/llvm/bin:$PATH python3 tools/capture/codeobj_diff.py " + a + " " + b + tail]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def baseline(stem):
    """the parent's committed source compiled as is by this image"""
    return compile_(open(os.path.join(HIP, stem + ".hip")).read(), f"base_{stem}")


def isa_check(h):
    bad = 0
    base = {stem: baseline(stem) for stem in PARENTS}
    # (a) the emitted objects at H 2560 == the parents, twin by twin
    objs, syms = {}, []
    for o in OBJECTS:
        t, s = emit(FN_H, o)
        objs[o] = compile_(t, f"fn_{o}")
        syms += s
    for stem in PARENTS:
        obj = objs[next(o for o, ps in OBJECTS.items() if stem in ps)]
        pairs = [(n, p) for s, p, n in syms if s == stem]
        rc, txt = codeobj_diff(obj, base[stem], pairs)
        same = rc == 0 and txt.count("IDENTICAL") == len(pairs)
        bad += not same
        print(f"  isa {'SAME' if same else 'DIFF'} {stem}: {len(pairs)} twins at H {FN_H} == the parent (baseline)")
        if not same or os.environ.get("QW4_ISA_VERBOSE"):
            print("    " + txt.strip().replace("\n", "\n    "))
    # (b) each parent re-spelled whole at H: differs from the shipped parent in exactly the twin set
    for stem, (_, twins) in PARENTS.items():
        obj = compile_(respelled(stem, h), f"{stem}_h{h}")
        rc, txt = codeobj_diff(obj, base[stem])
        diff = set(re.findall(r"^(\w+): DIFFERS", txt, re.M))
        same = set(re.findall(r"^(\w+): \d+ instructions, IDENTICAL", txt, re.M))
        only = re.findall(r"^(\w+):.*ONLY IN", txt, re.M) + re.findall(r"^(\w+): MISSING", txt, re.M)
        ok = diff == set(twins) and not only
        bad += not ok
        print(f"  set {'OK  ' if ok else 'FAIL'} {stem} at H {h}: {len(diff)} kernels move (the twins), "
              f"{len(same)} H-free kernels instruction-identical to the parent (baseline)")
        if not ok:
            print(f"    moved {sorted(diff)} vs twins {sorted(twins)}; only/missing {only}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--isa", action="store_true")
    a = ap.parse_args()
    rc = 0
    for obj in OBJECTS:
        text, syms = emit(a.hidden, obj)
        path = out_path(a.hidden, obj)
        if not a.check:
            open(path, "w").write(text)
            for s, p, n in syms:
                print(f"{n}  <- {s}:{p}")
            continue
        have = open(path).read() if os.path.exists(path) else ""
        if have != text:
            print(f"FAIL {os.path.relpath(path, ROOT)} differs from the generator's output (re-run without --check)")
            rc = 1
        else:
            print(f"ok {os.path.relpath(path, ROOT)} == generator output ({len(syms)} symbols)")
    if not a.check:
        return 0
    moved = [s for s in PARENTS if respelled(s, FN_H) != open(os.path.join(HIP, s + ".hip")).read()]
    if moved:
        print(f"FAIL the transform at H {FN_H} re-spells {moved}")
        rc = 1
    else:
        print(f"ok at H {FN_H} the transform returns every parent's text byte for byte ({len(PARENTS)} parents)")
    if a.isa:
        bad = isa_check(a.hidden)
        print(f"{'ok' if not bad else 'FAIL'} isa: {bad} failures")
        rc |= bool(bad)
    return rc


if __name__ == "__main__":
    sys.exit(main())
