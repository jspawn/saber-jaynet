import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from df2_stalls import analyze


class StallTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        step = dict(i=3, c="d1", t=100, wall=299, hand=285, tgt_dev=10,
                    tgt_wait=11, pf_wall=0)
        (self.root / "steps.jsonl").write_text(json.dumps(step))

    def run_trace(self, readings):
        with (self.root / "monitor.jsonl").open("w") as f:
            for t, count in readings:
                row = {"t": t, "vm": {}, "vram_1": 100, "vram_2": 100,
                       "stats_1/evicted_ms": count, "stats_2/evicted_ms": count,
                       "stats_3/evicted_ms": 0}
                print(json.dumps(row), file=f)
        return analyze(self.root)

    def test_simultaneous_evictions_and_short_target(self):
        report = self.run_trace([(0, 0), (95, 70), (390, 70), (400, 353)])
        idle, active = report["eviction_events"]
        self.assertEqual(idle["slow_steps"], [])
        self.assertEqual(active["evicted_ms"], [283, 283])
        self.assertEqual(active["slow_steps"], [3])
        self.assertEqual(report["max_target_ms"], 10)
        self.assertEqual(report["max_decode_wall_ms"], 299)

    def test_missing_coverage(self):
        with self.assertRaisesRegex(ValueError, "cover decode"):
            self.run_trace([(101, 0), (400, 0)])

    def test_counter_reset(self):
        with self.assertRaisesRegex(ValueError, "backwards"):
            self.run_trace([(0, 100), (400, 0)])

    def test_cache_readiness_relative_to_listen(self):
        (self.root / "timed.log").write_text(
            "2026-12-16T12:25:24.000000000-06:00 fnptree113 rank0: ON\n"
            "2026-12-16T12:25:24.005000000-06:00 fnserve listening 127.0.0.1\n"
            "2026-12-16T12:25:24.012000000-06:00 fnptree113 rank1: ON\n")
        result = self.run_trace([(0, 0), (400, 0)])
        self.assertEqual(result["startup"], {"cache0_after_listen_ms": -5,
                                             "cache1_after_listen_ms": 7})

    def test_evictions_can_land_in_adjacent_samples(self):
        rows = []
        for t, a, b in [(0, 0, 0), (390, 0, 0), (400, 283, 0), (410, 283, 284)]:
            rows.append(json.dumps({"t": t, "vm": {}, "vram_1": 100, "vram_2": 100,
                                    "stats_1/evicted_ms": a, "stats_2/evicted_ms": b}))
        (self.root / "monitor.jsonl").write_text("\n".join(rows))
        events = analyze(self.root)["eviction_events"]
        self.assertEqual([e["slow_steps"] for e in events], [[3], [3]])
