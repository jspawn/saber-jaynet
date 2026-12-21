"""Profile D-Flash 2 using the served rank-zero step ledger."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys
import time
from urllib.request import Request, urlopen


PROMPTS = [
    "Warm up. Count from one to a hundred.",
    "Write a Python LRU cache with a capacity limit, then add unit tests.\n",
    "Explain how to derive the sum of the first n squares. Give two proofs.\n",
    "Continue the numbered list, one square per line.\n1: 1\n2: 4\n3: 9\n4: 16\n",
    "Describe how a train dispatcher solves scheduling conflicts. Give concrete examples.\n",
]


def collect(root, port):
    url = f"http://127.0.0.1:{port}/v1"
    with urlopen(url + "/models", timeout=10) as resp:
        model = json.load(resp)["data"][0]["id"]
    results = []
    for i, prompt in enumerate(PROMPTS):
        count = 128 if i == 0 else 512
        body = dict(model=model, messages=[dict(role="user", content=prompt)], temperature=0, seed=42,
                    max_tokens=count, return_token_ids=True)
        req = Request(url + "/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        start = time.monotonic()
        with urlopen(req, timeout=120) as resp:
            data = json.load(resp)
        elapsed = time.monotonic() - start
        ids = data["choices"][0]["token_ids"]
        if not ids or len(ids) > count:
            raise ValueError(f"request {i}: received {len(ids)} of {count} tokens")
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        results.append(dict(model=model, prompt=i, tokens=len(ids), sha256=digest, seconds=elapsed))
        (root / "requests.json").write_text(json.dumps(results, indent=2))
        print(root.name, i, len(ids), digest[:12], round(elapsed, 3), flush=True)


def summarize(rows):
    def avg(key):
        return mean(r[key] for r in rows)

    result = {key: avg(key) for key in (
        "cycle", "tgt_dev", "df2_setup", "df2_append", "df2_gap", "df2_draft",
        "tgt_wall", "post", "hand", "commit", "tok", "df2_accepted", "df2_proposed",
    )}
    result["steps"] = len(rows)
    for key in ("cycle", "tgt_dev"):
        values = [r[key] for r in rows]
        result[key + "_median"] = median(values)
        result[key + "_max"] = max(values)
    if "hc_bf16_fused" in rows[0]:
        result["fused_mixers"] = avg("hc_bf16_fused")
        result["target_launches"] = avg("target_launches")
    result["tokens_per_second"] = 1000 * avg("tok") / avg("cycle")
    result["acceptance"] = avg("df2_accepted") / avg("df2_proposed")
    result["outside_gpu_span"] = avg("cycle") - sum(
        avg(k) for k in ("tgt_dev", "df2_setup", "df2_append", "df2_gap", "df2_draft")
    )
    return {k: round(v, 5) for k, v in result.items()}


def read_mode(root):
    reqs = json.loads((root / "requests.json").read_text())
    if len(reqs) != len(PROMPTS):
        raise ValueError("incomplete set of requests")
    log = (root / "server.log").read_text()
    if ("fnmix fused BF16" in log) != (root.name != "split") or "backend bf16" not in log:
        raise ValueError(f"incorrect mixer in {root}")
    if ("qw4_hc_du_tile_" in log) != (root.name == "tiled"):
        raise ValueError(f"incorrect weight layout in {root}")
    if ("moe_front_e256_nw16_s4_dpp" in log) != (root.name in ("front10", "both", "combined")):
        raise ValueError(f"incorrect routing kernel in {root}")
    if ("qw4_gdn_join16_" in log) != (root.name in ("gdn", "combined")):
        raise ValueError(f"incorrect GDN kernel in {root}")
    with (root / "steps.jsonl").open() as f:
        if json.loads(next(f))["format"] != "fn75-step/1":
            raise ValueError("unexpected step format")
        records = [json.loads(line) for line in f]
    # Each request begins with a prefill. Ignore the warmup request.
    groups = []
    for rec in records:
        if rec["c"] == "p":
            groups.append([])
        elif rec["c"] == "d1" and groups:
            groups[-1].append(rec)
        else:
            raise ValueError(f"unexpected step shape {rec['c']}")
    if len(groups) != len(reqs):
        raise ValueError(f"expected {len(reqs)} prefills, got {len(groups)}")

    def pickup(r):
        return r["t"] + r["prep"] + r["hand"]

    rows = []
    for i, group in enumerate(groups[1:], 1):
        if not group or sum(r["tok"] for r in group) + 1 < reqs[i]["tokens"]:
            raise ValueError(f"incomplete trace for prompt {i}")
        # Rank-zero pickup to next pickup includes this round's post-reply
        # work exactly once. The scheduler's wall instead includes prior work.
        for r, nxt in zip(group, group[1:]):
            if r["cap"] or "df2_draft" not in r or r["df2_proposed"] == 0:
                raise ValueError(f"unmeasured decode at step {r['i']}")
            r["cycle"] = pickup(nxt) - pickup(r)
            if r["cycle"] <= 0 or r["tgt_dev"] <= 0:
                raise ValueError(f"invalid timing at step {r['i']}")
            rows.append(r)
    result = {"all": summarize(rows)}
    for width in sorted({r["ew"] for r in rows}):
        result[f"width_{width}"] = summarize([r for r in rows if r["ew"] == width])
    signature = [(r["ew"], r["tok"], r["df2_accepted"], r["df2_proposed"]) for r in rows]
    return reqs, result, signature


def graph_delta(root, groups):
    # A boot captures multiple context bands plus partial graphs. Only
    # compare complete Qwen4 graphs matching the observed replay counts.
    graphs = {}
    for line in (root / "server.log").read_text().splitlines():
        if not line.startswith("fnsymbols rows=") or " layers=0..41 " not in line:
            continue
        _, shape, _, data = line.split(" ", 3)
        width = int(shape.split("=")[1])
        counts = Counter(json.loads(data))
        measured = groups.get(f"width_{width}", {}).get("target_launches")
        if sum(counts.values()) == measured:
            if width in graphs and graphs[width] != counts:
                raise ValueError(f"ambiguous symbol counts for width {width}")
            graphs[width] = counts
    if 8 in graphs and 10 in graphs:
        delta = dict(added=graphs[10] - graphs[8], removed=graphs[8] - graphs[10])
        (root / "width_delta.json").write_text(json.dumps(delta, indent=2) + "\n")


def report(root):
    launch_savings = {"front10": 40, "attention": 10, "gdn": 30, "combined": 80, "both": 50}
    left, right = "split", "fused"
    for mode in ("tiled", *launch_savings):
        if (root / mode).exists():
            left, right = ("split" if (root / "split").exists() else "fused"), mode
            break
    a, baseline, sa = read_mode(root / left)
    b, candidate, sb = read_mode(root / right)
    for i, (x, y) in enumerate(zip(a, b)):
        if any(x[k] != y[k] for k in ("model", "tokens", "sha256", "prompt")):
            raise ValueError(f"output mismatch on request {i}")
    if sa != sb:
        raise ValueError("the two runs selected different widths or accepted different drafts")
    if "fused_mixers" in baseline["all"]:
        for group, s in baseline.items():
            f = candidate[group]
            if f["fused_mixers"] <= 0 or s["fused_mixers"] != (0 if left == "split" else f["fused_mixers"]):
                raise ValueError(f"incorrect mixer dispatch in {group}")
            saved = f["fused_mixers"] - s["fused_mixers"]
            if right in launch_savings:
                per_step = launch_savings[right]
                if "width_10" not in candidate:
                    raise ValueError("width 10 was never measured")
                if group == "all":
                    saved += per_step * candidate["width_10"]["steps"] / f["steps"]
                elif group == "width_10":
                    saved += per_step
            if abs(s["target_launches"] - f["target_launches"] - saved) > 0.001:
                raise ValueError(f"unexpected launch difference in {group}")
    result = {left: baseline, right: candidate}
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    print("Matching token IDs across all requests")
    for mode, groups in result.items():
        graph_delta(root / mode, groups)
        for name, row in groups.items():
            print(mode, name, row)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(Path(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "report":
        report(Path(sys.argv[2]))
    else:
        raise SystemExit("expected collect or report")
