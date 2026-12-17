#!/usr/bin/env python3
"""QW4-WP2d: generate `crates/saber-kernels/hip/flashnext_t8far_h2048.hip` -- FN164's mixer-out push GEMV
(`flashnext_t8far`, `--fn-mixer-ar-push`) at Qwen4-35B-A3B's hidden 2,048.

The ONE shape constant of the shipped object is the SUM row's 16-byte word count `W16 = 2560 / 8` (N = ldc = the hidden
size); every other quantity is a kernarg or the grid (N / 64 workgroups: 32 at 2,048, inside FN164's 40 counters /
flags). The twin = `tools/gen_fn164_t8far.py`'s text (asserted == the committed `flashnext_t8far.hip` first) with that
line re-spelled and every kernel renamed `<name>_h2048` (`fn164_delay` too: the probe's skew kernel), in its OWN object
(no flag added: the parent builds at the default contraction). At hidden 2,560 the re-spelling returns the parent text
byte for byte (asserted).

    python3 tools/gen_qw4_t8far.py          # write
    python3 tools/gen_qw4_t8far.py --check  # exit 1 if the committed file differs
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gen_fn164_t8far as G  # noqa: E402

OUT = G.HIP / "flashnext_t8far_h2048.hip"
W16_OLD = "  constexpr int W16 = 2560 / 8;   // 16-byte words a row of the SUM (N = ldc = 2,560)\n"


def respell(txt, hidden):
    assert txt.count(W16_OLD) == 1
    if hidden == 2560:
        return txt
    txt = txt.replace(W16_OLD, f"  constexpr int W16 = {hidden} / 8;   // 16-byte words a row of the SUM (N = ldc = "
                               f"{hidden:,}; QW4-WP2d)\n")
    names = re.findall(r'extern "C" __global__[^\n]*? void (\w+)\(', txt)
    assert len(names) == 13, names
    for nm in sorted(names, key=len, reverse=True):
        txt, c = re.subn(rf"\b{nm}\(", f"{nm}_h{hidden}(", txt)
        assert c == 1, (nm, c)
    head = (f"// QW4-WP2d: the hidden-{hidden} twin of `flashnext_t8far` (tools/gen_qw4_t8far.py): the parent's text with\n"
            f"// W16 = {hidden} / 8 and the `_h{hidden}` names; nothing else differs.\n")
    return head + txt


def main():
    parent = G.gen(G.T141.read_text(), G.T8P.read_text())
    assert G.OUT.read_text() == parent, "flashnext_t8far.hip != its generator (re-run tools/gen_fn164_t8far.py --check)"
    assert respell(parent, 2560) == parent
    txt = respell(parent, 2048)
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != txt:
            print("DIFFERS: flashnext_t8far_h2048.hip")
            sys.exit(1)
        print("flashnext_t8far_h2048.hip == generator (the parent at 2,560 == flashnext_t8far.hip)")
        return
    OUT.write_text(txt)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(txt)} B)")


if __name__ == "__main__":
    main()
