"""Compare Qwen4 TP2 rank 0, first GDN layer, against a sequential FP32 recurrence."""
import json
import re
import sys
from pathlib import Path

import numpy as np


def read_chunk(root, key, field, dtype):
    raw = np.fromfile(root / f"{key}_{field}.bin", dtype=dtype)
    if dtype == "<u2":
        return (raw.astype("<u4") << 16).view("<f4")
    return raw.astype(np.float32)


def evaluate(root, wide):
    run = json.loads((root / "run.json").read_text())
    assert run["state_f32"] == wide
    prompt = run["runs"]["conc1_pass0"][0]["prompts"][0]
    keys = sorted((p.stem[:-3] for p in root.glob("*_ht.bin")),
                  key=lambda k: int(re.match(r"c(\d+)", k)[1]))
    assert keys and len(keys) * 512 == prompt["tokens"]
    errors = []
    ref = prev = None
    for key in keys:
        def load(field, dtype="<u2"):
            return read_chunk(root, key, field, dtype)

        gates = load("g", "<f4").reshape(512, -1)
        heads = gates.shape[1]
        beta = load("beta", "<f4").reshape(512, heads)
        values = load("v").reshape(512, heads, 128)
        k = load("k").reshape(512, -1, 128)
        k = np.repeat(k, heads // k.shape[1], axis=1)
        dtype = "<f4" if wide else "<f2"
        h0 = load("h0", dtype).reshape(heads, 128, 128)
        ht = load("ht", dtype).reshape(h0.shape)
        if prev is None:
            assert not h0.any()
            ref = h0.copy()
        else:
            np.testing.assert_array_equal(h0, prev)
        # The prefill kernel supplies normalized keys and cumulative log decay
        # within 64-token blocks. Undo the scan before token-by-token replay.
        decay = gates.copy()
        blocks = decay.reshape(-1, 64, heads)
        blocks[:, 1:] = np.diff(blocks, axis=1)
        for kt, vt, bt, scale in zip(k, values, beta, np.exp(decay)):
            ref *= scale[:, None, None]
            delta = (vt - np.einsum("hvk,hk->hv", ref, kt)) * bt[:, None]
            ref += delta[:, :, None] * kt[:, None, :]
        prev = ht
        assert np.isfinite(ht).all() and np.isfinite(ref).all()
        errors.append(float(np.linalg.norm(ht - ref) / np.linalg.norm(ref)))
    print(root.name, "relative L2 vs sequential FP32 (mean, last)", np.mean(errors), errors[-1])
    logits = np.load(root / "logits_last.npy").astype(np.float64)
    assert np.isfinite(logits).all() and np.ptp(logits) > 0
    x = logits - logits.max()
    return x - np.log(np.exp(x).sum()), [prompt["first"], *prompt["gen"]], ref


def main(root, pack):
    a, first, ref_a = evaluate(root / "f16", False)
    b, second, ref_b = evaluate(root / "f32", True)
    np.testing.assert_array_equal(ref_a, ref_b)
    assert a.shape == b.shape
    prefix = next((i for i, pair in enumerate(zip(first, second)) if pair[0] != pair[1]),
                  min(len(first), len(second)))
    print("KL(FP32 state || FP16 state) nats", np.exp(b) @ (b - a))
    print("greedy common prefix", prefix, "of", len(first), len(second))
    stats = pack / "fitq_stats.json"
    if stats.exists():
        records = json.loads(stats.read_text())["stats"]
        for proj in ("in_proj_qkv", "in_proj_z", "out_proj"):
            wmse = [v["wmse"] for name, v in records.items()
                    if name.endswith(".linear_attn." + proj) and "wmse" in v]
            if wmse:
                print(proj, "pack WMSE median over", len(wmse), "layers", np.median(wmse))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
