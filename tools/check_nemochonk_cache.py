"""Compare two fresh, isolated NemoChonk servers sequentially (MAX_CHUNK=64)."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path, help="new reference file, cache disabled")
    mode.add_argument("--compare", type=Path, help="reference file, cache enabled")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"

    def fetch(path, data=None):
        request = Request(url + path, data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            return response.read()

    def counter(name):
        rows = fetch("metrics").decode().splitlines()
        (value,) = [float(x.split()[-1]) for x in rows if x.startswith("saber:" + name)]
        return value

    if counter("prompt_tokens_total"):
        raise RuntimeError("Use a fresh test server")
    model = json.loads(fetch("v1/models"))["data"][0]["id"]
    a = [1, 3] + [1100 + (j * 371) % 9000 for j in range(2400)]
    b = [1, 3] + [3000 + (j * 7) % 5000 for j in range(400)]
    # Exact multiples, changed tails, unrelated readers, wrapped draft ring,
    # shorter request and a prompt below the first chunk boundary.
    cases = [
        (a[:381], 0), (a[:381], 320), (a[:350] + [1101], 320),
        (b[:300], 0), (a[:2200], 320), (b[:331], 256),
        (a[:2190] + [1234], 2176), (a[:2200], 2176),
        (a[:2045], 0), (a[:60], 0),
    ]
    results = []
    total = 0
    for tokens, expected in cases:
        if counter("num_requests_running") or counter("num_requests_waiting"):
            raise RuntimeError("Test server busy")
        prompt = tokens + [4, 34, 35]
        payload = dict(model=model, seed=42, temperature=0, max_tokens=8, ignore_eos=True,
                       return_token_ids=True, logprobs=2, prompt=prompt)
        start = time.monotonic()
        result = json.loads(fetch("v1/completions", json.dumps(payload).encode()))
        cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
        print(f"prompt={len(prompt)} cached={cached} seconds={time.monotonic()-start:.3f}",
              flush=True)
        if cached != (expected if args.compare else 0):
            raise ValueError(f"Unexpected cache count in request {len(results)+1}")
        total += cached
        choice = result["choices"][0]
        if len(choice["token_ids"]) != 8 or len(choice["logprobs"]["token_logprobs"]) != 8:
            raise ValueError("Incomplete generation")
        results.append(dict(ids=choice["token_ids"], lp=choice["logprobs"]))
    if counter("cached_prompt_tokens_total") != total:
        raise ValueError("Prometheus and OpenAI cache counts differ")
    if args.record:
        with args.record.open("x") as output:
            json.dump(results, output)
    else:
        reference = json.loads(args.compare.read_text())
        for i, (actual, expected) in enumerate(zip(results, reference, strict=True), 1):
            if actual != expected:
                raise ValueError(f"Token IDs or log probabilities differ in request {i}")
        print(f"Exact parity across {len(results)} requests, {total} tokens reused")


if __name__ == "__main__":
    main()
