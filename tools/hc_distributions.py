"""Score full vocabulary TP2 BF16 rows against the same held-out token IDs."""
import json
from pathlib import Path
import sys
import numpy as np

VOCAB = 248320
ROWS = 256
MODES = ("bf16", "hc8")


def scores(root, case, mode, greedy):
    shards = []
    for rank in range(2):
        path = root / mode / f"{case}.rank{rank}.bf16"
        if path.stat().st_size != ROWS * VOCAB:
            raise ValueError(f"bad shard size {path}")
        shards.append(np.memmap(path, dtype="<u2", mode="r", shape=(ROWS, VOCAB // 2)))
    for i in range(0, ROWS, 16):
        raw = np.concatenate([x[i:i+16] for x in shards], axis=1)
        logits = (raw.astype(np.uint32) << 16).view(np.float32)
        if not np.isfinite(logits).all() or np.any(np.ptp(logits, axis=1) == 0):
            raise ValueError(f"invalid logits in {mode}/{case}")
        # Use the engine's lowest-token-ID tie break even at the top-five boundary.
        lp = logits.astype(np.float64)
        lp -= lp.max(axis=1, keepdims=True)
        lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
        ids = np.empty((16, 5), dtype=np.int32)
        for k in range(5):
            ids[:, k] = logits.argmax(axis=1)
            logits[np.arange(16), ids[:, k]] = -np.inf
        if not np.array_equal(ids[:, 0], greedy[i:i+16]):
            raise ValueError(f"rank reconstruction disagrees with engine {mode}/{case} at {i}")
        yield lp, ids


def compare(root, case, picks):
    labels = [json.loads((root / mode / f"{case}.json").read_text()) for mode in MODES]
    if labels[0] != labels[1] or len(labels[0]) != ROWS + 1:
        raise ValueError(f"mismatched labels {case}")
    streams = [scores(root, case, m, picks[m][case]) for m in MODES]
    blocks = []
    for i, ((a, ai), (b, bi)) in enumerate(zip(*streams, strict=True)):
        target = labels[0][1+i*16:17+i*16]
        kl = (np.exp(a) * (a - b)).sum(axis=1)
        overlap = (ai[:, :, None] == bi[:, None, :]).any(axis=2).mean(axis=1)
        blocks.append(np.column_stack((-a[np.arange(16),target], -b[np.arange(16),target],
                                        kl, ai[:,0] == bi[:,0], overlap, overlap == 1)))
    return np.concatenate(blocks)


def summarize(data):
    a, b, kl, top1, overlap, same = data.mean(axis=0)
    return dict(rows=len(data), bf16_ppl=np.exp(a), hc8_ppl=np.exp(b),
                ppl_change_pct=100*np.expm1(b-a), mean_kl_nats=kl,
                p95_kl_nats=np.quantile(data[:,2], .95), top1_pct=100*top1,
                top5_overlap_pct=100*overlap, top5_set_equal_pct=100*same)


def main(root):
    picks = {}
    for m in MODES:
        run = json.loads((root / f"{m}.json").read_text())
        if not run["ar_exact"] or run["ar_calls"]["wht6"] or run["state_f32"]:
            raise ValueError("unexpected transport or state precision")
        picks[m] = {g["prompts"][0]["id"]: g["prompts"][0]["gen"]
                    for g in run["runs"]["conc1_pass0"]}
    cases = sorted(p.name for p in (root / "inputs").iterdir())
    if len(cases) != 22 or any(set(picks[m]) != set(cases) for m in MODES):
        raise ValueError("incomplete cases")
    groups = {}
    for case in cases:
        kind, context, sample = case.split("-")
        rows = compare(root, case, picks)
        groups.setdefault(kind + "-" + context, []).append(rows)
        if sample == "0":
            groups.setdefault("paired-" + context, []).append(rows)
        if context == "0512":
            groups.setdefault("short", []).append(rows)
        print(case, "checked", flush=True)
    results = {name: summarize(np.concatenate(parts)) for name, parts in groups.items()}
    (root / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
