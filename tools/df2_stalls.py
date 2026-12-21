"""Correlate Qwen4 step wall times with per-process KFD queue eviction counters."""
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
import time

from df2_profile import collect, read_mode

VM_KEYS = {"pgmigrate_success", "compact_daemon_migrate_scanned", "compact_stall",
           "thp_collapse_alloc", "thp_fault_fallback", "pswpout", "pgmajfault"}


def sample(kfd):
    row = {"t": time.time_ns() / 1e6}
    for pattern in ("stats_*/evicted_ms", "counters_*/*", "vram_*"):
        for path in kfd.glob(pattern):
            key = str(path.relative_to(kfd))
            row[key] = int(path.read_text())
    row["busy"] = {card.parts[-3]: int(card.read_text()) for card in
                   Path("/sys/class/drm").glob("card[0-9]*/device/gpu_busy_percent")
                   if card.parts[-3][4:].isdigit()}
    row["vm"] = {key: int(value) for key, value in
                 (line.split() for line in Path("/proc/vmstat").read_text().splitlines())
                 if key in VM_KEYS}
    return row


def monitor(root, port, container):
    pid = subprocess.check_output(
        ["podman", "inspect", "-f", "{{.State.Pid}}", container], text=True).strip()
    kfd = Path("/sys/class/kfd/kfd/proc") / str(int(pid))
    first = sample(kfd)
    if not any(key.endswith("/evicted_ms") for key in first):
        raise RuntimeError(f"No KFD eviction statistics for {container} at {kfd}")
    stop = Event()
    samples = [first]
    errors = []

    def watch():
        try:
            while not stop.wait(0.01):
                samples.append(sample(kfd))
        except OSError as exc:
            errors.append(exc)

    thread = Thread(target=watch)
    thread.start()
    try:
        if root.name == "stall-delay":
            time.sleep(4)
        collect(root, port)
    finally:
        stop.set()
        thread.join()
        samples.append(sample(kfd))
        with (root / "monitor.jsonl").open("w") as f:
            for row in samples:
                print(json.dumps(row), file=f)
    if errors:
        raise errors[0]


def startup_times(root):
    """Podman timestamps describe log emission, independent of decode timings."""
    path = root / "timed.log"
    times = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            for name, marker in (("listen", "fnserve listening "),
                                 ("cache0", "fnptree113 rank0: ON"),
                                 ("cache1", "fnptree113 rank1: ON")):
                if marker in line:
                    times[name] = datetime.fromisoformat(line.split()[0]).timestamp() * 1000
    if "listen" not in times:
        return {}
    return {k + "_after_listen_ms": round(t - times["listen"], 2)
            for k, t in times.items() if k != "listen"}


def analyze(root):
    samples = [json.loads(line) for line in (root / "monitor.jsonl").read_text().splitlines()]
    steps = [x for x in map(json.loads, (root / "steps.jsonl").read_text().splitlines()) if "i" in x]
    decode = [x for x in steps if x["c"] == "d1"]
    if len(samples) < 2 or not decode:
        raise ValueError("incomplete counter or decode trace")
    start = decode[0]["t"]
    # KFD also exposes an unused integrated GPU. Select only devices with
    # process VRAM allocations and never add simultaneous rank evictions.
    keys = [k for k in samples[0] if k.endswith("/evicted_ms")
            and int(samples[0].get(k.replace("stats_", "vram_").removesuffix("/evicted_ms"), 0)) > 0]
    if len(keys) != 2:
        raise ValueError(f"expected two active KFD devices, got {keys}")
    if samples[0]["t"] > start or samples[-1]["t"] < decode[-1]["t"]:
        raise ValueError("monitor did not cover decode")
    events = []
    for prev, cur in zip(samples, samples[1:]):
        delta = [int(cur[k]) - int(prev[k]) for k in keys]
        if min(delta) < 0 or cur["t"] < prev["t"]:
            raise ValueError("eviction counter or clock moved backwards")
        if max(delta) < 10:
            continue
        # The counter is cumulative. A delta may cover multiple evictions.
        # Approximate their window and include one sample of uncertainty.
        end = cur["t"]
        begin = prev["t"] - max(delta)
        before = min(samples, key=lambda x: abs(x["t"] - begin))
        vm = {k: v - before["vm"][k] for k, v in cur["vm"].items() if k in VM_KEYS}
        events.append(dict(end_ms=round(end - start, 2), evicted_ms=delta, host_vm=vm,
                           slow_steps=[x["i"] for x in steps if x["wall"] > 35
                                       and x["t"] <= end and x["t"] + x["wall"] >= begin]))
    slow = [{k: x[k] for k in ("i", "c", "wall", "hand", "tgt_dev", "tgt_wait", "pf_wall")}
            for x in steps if x["wall"] > 35]
    return dict(devices=keys, startup=startup_times(root), first_handoff_ms=steps[0]["hand"],
                max_decode_wall_ms=max(x["wall"] for x in decode),
                max_target_ms=max(x["tgt_dev"] for x in decode),
                max_decode_after_1s_ms=max((x["wall"] for x in decode if x["t"] >= start + 1000),
                                           default=None),
                last_decode_ms=round(decode[-1]["t"] - start, 2),
                unmonitored_tail_ms=round(max(0, decode[-1]["t"] + decode[-1]["wall"] - samples[-1]["t"]), 2),
                max_sample_gap_ms=round(max(b["t"] - a["t"] for a, b in zip(samples, samples[1:])), 2),
                slow_steps=slow, eviction_events=events)


def report(root):
    reference = None
    results = {}
    for mode in sorted(p.parent for p in root.glob("*/requests.json")):
        requests, _, signature = read_mode(mode)
        ident = ([(r["model"], r["prompt"], r["tokens"], r["sha256"]) for r in requests], signature)
        if reference is not None and reference != ident:
            raise ValueError(f"token or speculation mismatch in {mode}")
        reference = ident
        results[mode.name] = analyze(mode)
    if len(results) != 2:
        raise ValueError("expected a pair of stall profiles")
    (root / "stalls.json").write_text(json.dumps(results, indent=2) + "\n")
    for mode, result in results.items():
        print(mode, "first handoff ms", result["first_handoff_ms"],
              "max decode wall ms", result["max_decode_wall_ms"],
              "max target ms", result["max_target_ms"])
        for event in result["eviction_events"]:
            if event["slow_steps"]:
                print("WARNING", mode, "slow steps", event["slow_steps"],
                      "overlap KFD eviction (ms per GPU)", event["evicted_ms"])


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        monitor(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == "report":
        report(Path(sys.argv[2]))
    else:
        raise SystemExit("expected collect or report")
