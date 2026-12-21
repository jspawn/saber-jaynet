"""Summarize fixed-input TP2 mixer runs from hc_check.sh."""
import json
from pathlib import Path
from statistics import median
import sys


def read(root, mode):
    data = json.loads((root / (mode + ".json")).read_text())
    assert data["state_f32"] == mode.endswith("_f32")
    assert data["ar_exact"] and data["ar_calls"]["wht6"] == 0
    runs = [data["runs"][f"conc1_pass{i}"][0] for i in range(4)]
    prompts = [run["prompts"][0] for run in runs]
    # The dump path writes the final prefill row once as logits_last.npy
    # and reports a null hash for it. Check that row separately below.
    dump = (root / (mode + ".npy")).exists()
    for p in prompts:
        assert p["tokens"] == (512 if dump else 2048)
        assert (data["ar_calls"]["sdma"] > 0) == (p["tokens"] == 2048)
        assert len(p["row_sha"]) == 12
        if dump:
            assert p["row_sha"][0] is None
            p["row_sha"] = p["row_sha"][1:]
        assert all(p["row_sha"])
    print(mode, "prefill ms", median(p["prefill_ms"] for p in prompts[1:]),
          "decode ms/step", median(r["ms_per_step_host"] for r in runs[1:]),
          "SDMA calls", data["ar_calls"]["sdma"])
    return [(p["first"], p["gen"], p["row_sha"]) for p in prompts]


def compare(root):
    if (root / "fused.json").exists():
        for suffix in ("", "_f32"):
            a = read(root, "fused" + suffix)
            b = read(root, "bf16" + suffix)
            assert a == b and all(p == a[0] for p in a), "fused and split BF16 disagree"
            if (root / ("bf16" + suffix + ".npy")).exists():
                import numpy as np
                ref = np.load(root / ("bf16" + suffix + ".npy"))
                got = np.load(root / ("fused" + suffix + ".npy"))
                assert ref.shape == got.shape and ref.tobytes() == got.tobytes()
            print("Matching fused and split BF16 logits rows", sum(len(p[2]) for p in a))
        return
    for suffix in ("", "_f32"):
        a = read(root, "native" + suffix)
        b = read(root, "bf16" + suffix)
        assert a == b and all(p == a[0] for p in a), "native and BF16 disagree"
        print("Matching native and BF16 logits rows", sum(len(p[2]) for p in a))
    read(root, "hc8")
    if (root / "hc8.npy").exists():
        import numpy as np

        def log_probs(mode):
            x = np.load(root / (mode + ".npy")).astype(np.float64)
            assert np.isfinite(x).all() and np.ptp(x) > 0
            x -= x.max()
            return x - np.log(np.exp(x).sum())

        for suffix in ("", "_f32"):
            bf = np.load(root / ("bf16" + suffix + ".npy"))
            native = np.load(root / ("native" + suffix + ".npy"))
            assert bf.shape == native.shape and bf.tobytes() == native.tobytes()
        ref = log_probs("bf16")
        for mode in ("hc8", "native", "native_f32"):
            print("KL(BF16 ||", mode, ") nats", np.exp(ref) @ (ref - log_probs(mode)))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
