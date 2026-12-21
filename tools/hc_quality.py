"""Paired local GSM8K and Python output prediction smoke test."""
from pathlib import Path
import json
import math
import os
import random
import re
import sys
from urllib.request import Request, urlopen


def tasks():
    import pyarrow.parquet as pq
    corpus = Path(os.environ.get("HC_CORPUS", Path.home() / "pibench-local/corpus"))
    gsm = pq.read_table(corpus / "gsm8k_test.parquet").to_pylist()
    indices = random.Random(42).sample(range(len(gsm)), 64)
    expressions = [
        "sum((i*i + n) % 11 for i in range(n))",
        "int(str(n**3)[::-1])",
        "sum(i & (i >> 1) for i in range(n))",
        "len({(i*i + i) % n for i in range(n)})",
        "sum(range(n, -3, -3))",
        "sum(sorted([i % 7 for i in range(n)])[2:-1:3])",
        "sum(1 for i in range(n) for j in range(i) if (i+j)%3 == 0)",
        "sum(i for i in range(n) if i % 3 and i % 4)",
        "sum(i ^ j for i, j in enumerate(range(n, 0, -2)))",
        "sum(len(bin(i)) for i in range(n))",
        "sum(int(c) for c in str(2**n))",
        "sum(dict((i%5, i) for i in range(n)).values())",
    ]
    for i, index in enumerate(indices):
        ex = gsm[index]
        yield "gsm8k", index, ex["question"], int(ex["answer"].split("####")[-1].strip().replace(",", ""))
        if i < 48:
            n = [13, 19, 26, 31][i // 12]
            expr = expressions[i % 12]
            question = f"What integer does this Python 3 program print?\n\n    n = {n}\n    print({expr})"
            # Only the fixed source literals above are evaluated. No model output is executed.
            yield "python", i, question, eval(expr, {"n": n})


def collect(root, port):
    url = f"http://127.0.0.1:{port}/v1"
    with urlopen(url + "/models", timeout=10) as resp:
        model = json.load(resp)["data"][0]["id"]
    with (root / "scores.jsonl").open("x") as out:
        for i, (task, idx, question, expected) in enumerate(tasks()):
            prompt = question + "\nGive just the final integer as your answer, without units or punctuation."
            body = dict(model=model, messages=[dict(role="user", content=prompt)],
                        temperature=0, seed=42, max_tokens=2048, reasoning_effort="low")
            req = Request(url + "/chat/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
            with urlopen(req, timeout=180) as resp:
                data = json.load(resp)
            choice = data["choices"][0]
            answer = (choice["message"].get("content") or "").strip()
            nums = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
            got = float(nums[-1]) if nums else None
            record = dict(task=task, index=idx, expected=expected, answer=answer,
                          correct=got == expected, finish=choice["finish_reason"],
                          tokens=data["usage"]["completion_tokens"])
            print(json.dumps(record), file=out, flush=True)
            if i < 3 or i % 10 == 9:
                print(root.name, i+1, task, idx, got, expected, record["tokens"], flush=True)


def report(root):
    for task, count in [("gsm8k",64), ("python",48)]:
        def read(mode):
            rows = [json.loads(line) for line in (root / mode / "scores.jsonl").read_text().splitlines()]
            return [r for r in rows if r["task"] == task]
        a,b = read("bf16"),read("hc8")
        if len(a) != count or len(b) != count or any((x["index"],x["expected"]) != (y["index"],y["expected"]) for x,y in zip(a,b)):
            raise ValueError("unpaired results")
        wins = sum(x["correct"] and not y["correct"] for x,y in zip(a,b))
        losses = sum(y["correct"] and not x["correct"] for x,y in zip(a,b))
        n = wins + losses
        p = min(1, 2 * sum(math.comb(n,j) for j in range(min(wins,losses)+1)) / 2**n)
        print(task, count, "BF16, HC8", [sum(x["correct"] for x in rows) for rows in (a,b)],
              "only correct", wins,losses, "exact paired p",p,
              "length stops", [sum(x["finish"]=="length" for x in rows) for rows in (a,b)])


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        report(Path(sys.argv[2]))
