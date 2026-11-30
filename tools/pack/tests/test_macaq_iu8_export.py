#!/usr/bin/env python3

import os
from pathlib import Path
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import build_pack as bp  # noqa: E402
import macaq_iu8_export as export  # noqa: E402


class ExportStage(unittest.TestCase):
    def test_bf16_head_source_drops_the_fp8_scale(self):
        source = {"weight": "lm_head.weight", "quant": "fp8_channel",
                  "scale": "lm_head.weight_scale", "global_scale": None, "input_scale": None}
        plan = {"records": [{"name": "lm_head.w", "layout_id": 14, "sources": [source]}]}
        tensor = bp.Tensor("lm_head.weight", "unused", 0, 16, "BF16", [4, 2])
        export.rewrite_bf16_head(plan, {tensor.name: tensor})
        self.assertEqual(source, {"weight": "lm_head.weight", "quant": "bf16", "scale": None,
                                  "global_scale": None, "input_scale": None})
        with self.assertRaisesRegex(SystemExit, "not BF16"):
            source["quant"] = "fp8_channel"
            export.rewrite_bf16_head(plan, {})

    def test_missing_kv_scales_become_unit_bf16_constants(self):
        records = []
        for name in ("k_scale", "v_scale"):
            records.append({"name": f"layer.self_attn.{name}", "layout_id": 0,
                            "dtype": "BF16", "shape": [1], "shard_kind": "Replicated",
                            "sources": [{"weight": f"layer.self_attn.{name}", "quant": "as_stored",
                                         "scale": None, "global_scale": None, "input_scale": None}]})
        plan = {"records": records}
        present = bp.Tensor("layer.self_attn.v_scale", "unused", 0, 2, "BF16", [1])
        export.rewrite_unit_kv_scales(plan, {present.name: present})
        self.assertEqual(records[0]["sources"][0]["quant"], "unit_bf16")
        self.assertEqual(records[1]["sources"][0]["quant"], "as_stored")
        records[0]["shape"] = [2]
        with self.assertRaisesRegex(SystemExit, "unexpected missing KV-scale"):
            export.rewrite_unit_kv_scales(plan, {present.name: present})

    def test_links_source_and_calibration_and_hashes_provenance_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            calibration = root / "calibration"
            source.mkdir()
            calibration.mkdir()
            (source / "model-00001-of-00001.safetensors").write_bytes(b"source weights")
            (source / "config.json").write_text("{}")
            (calibration / "macaq_iu8.safetensors").write_bytes(b"calibrated codes")
            (calibration / "macaq_had32.safetensors").write_bytes(b"calibrated transforms")
            stage = root / "ckpt-iu8"
            export.prepare_stage(source, calibration, stage)
            for name in ("model-00001-of-00001.safetensors", "macaq_iu8.safetensors",
                         "macaq_had32.safetensors", "config.json"):
                self.assertTrue((stage / name).is_symlink())
            self.assertEqual((stage / "macaq_iu8.safetensors").read_bytes(), b"calibrated codes")
            self.assertEqual(export.file_sha256(stage / "macaq_iu8.safetensors"),
                             export.file_sha256(calibration / "macaq_iu8.safetensors"))

    def test_refuses_nonempty_stage_and_filename_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            calibration = root / "calibration"
            source.mkdir()
            calibration.mkdir()
            name = "model.safetensors"
            (source / name).write_bytes(b"source")
            (calibration / name).write_bytes(b"calibration")
            with self.assertRaisesRegex(SystemExit, "filename collision"):
                export.prepare_stage(source, calibration, root / "stage")
            (calibration / name).rename(calibration / "codes.safetensors")
            stage = root / "stage"
            (stage / "keep").write_text("do not replace")
            with self.assertRaisesRegex(SystemExit, "not empty"):
                export.prepare_stage(source, calibration, stage)


if __name__ == "__main__":
    unittest.main()
