#!/usr/bin/env python3
"""Pack a calibrated Saber MACaQ-W4A8 checkpoint without copying its source weights.

The calibration directory holds ``*.safetensors`` files with the plan's ``weight_i4`` /
``weight_i8`` codes, their f32 row scales, and the four ``macaq_had32`` transform vectors per
layer. The source directory is the original BF16 checkpoint. A staging directory of symlinks gives
``build_pack.py`` one logical checkpoint; its explicit unused-source option omits the original
non-replicated decoder matrices while preserving embeddings, norms, head and vision tensors.

    tools/pack/macaq_iu8_export.py --source MODEL --calibration WORK/calibrated \
        --plan-json PLAN --stage WORK/ckpt-iu8 --out PACK
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import build_pack as bp


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rewrite_bf16_head(plan: dict, tensors: dict) -> None:
    for record in plan["records"]:
        if record["name"] != "lm_head.w":
            continue
        if record["layout_id"] != bp.LAYOUT_BF16_FROM_FP8_CHANNEL:
            raise SystemExit(f"unexpected BF16 head layout: {record['layout_id']}")
        source = record["sources"][0]
        tensor = tensors.get(source["weight"])
        if tensor is None or tensor.dtype != "BF16":
            raise SystemExit("lm_head.weight is absent or not BF16")
        source.update(quant="bf16", scale=None, global_scale=None, input_scale=None)


def rewrite_unit_kv_scales(plan: dict, tensors: dict) -> None:
    for record in plan["records"]:
        for source in record["sources"]:
            name = source["weight"]
            if not name.endswith((".self_attn.k_scale", ".self_attn.v_scale")) or name in tensors:
                continue
            if (record["layout_id"] != bp.LAYOUT_RAW or record["dtype"] != "BF16"
                    or record["shape"] != [1] or record["shard_kind"] != "Replicated"):
                raise SystemExit(f"unexpected missing KV-scale record: {record['name']}")
            source.update(quant="unit_bf16", scale=None, global_scale=None, input_scale=None)


def prepare_stage(source: Path, calibration: Path, stage: Path) -> None:
    if stage.exists() and any(stage.iterdir()):
        raise SystemExit(f"staging directory is not empty: {stage}")
    stage.mkdir(parents=True, exist_ok=True)
    sources = sorted(source.glob("*.safetensors"))
    calibrated = sorted(calibration.glob("*.safetensors"))
    if not sources:
        raise SystemExit(f"no source safetensors in {source}")
    if not calibrated:
        raise SystemExit(f"no calibrated safetensors in {calibration}")
    seen = set()
    for path in sources + calibrated:
        if path.name in seen:
            raise SystemExit(f"source/calibration filename collision: {path.name}")
        seen.add(path.name)
        os.symlink(path.resolve(), stage / path.name)
    for name in bp.TIER_EXTRAS:
        path = source / name
        if path.exists():
            os.symlink(path.resolve(), stage / name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--digest-chunk-mib", type=int, default=bp.DEFAULT_CHUNK_BYTES >> 20)
    parser.add_argument("--build-unix", type=int, default=0)
    args = parser.parse_args(argv)
    source = args.source.resolve()
    calibration = args.calibration.resolve()
    plan = json.loads(args.plan_json.read_text())
    iu8 = plan.get("macaq_iu8")
    if plan.get("producer") != "saber-packplan" or not iu8 or not plan.get("macaq_had"):
        raise SystemExit("the plan must be saber-packplan --macaq-had --macaq-iu8 output")
    if plan.get("head") != "bf16":
        raise SystemExit("the DaisyRose experiment requires the checkpoint's BF16 head")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"output directory is not empty: {args.out}")
    prepare_stage(source, calibration, args.stage)
    source_files = sorted(source.glob("*.safetensors"))
    source_tensors, _ = bp.collect_tensors([str(path) for path in source_files])
    tensor_map = {tensor.name: tensor for tensor in source_tensors}
    rewrite_bf16_head(plan, tensor_map)
    rewrite_unit_kv_scales(plan, tensor_map)
    effective_plan = args.stage / "saber-plan.json"
    effective_plan.write_text(json.dumps(plan) + "\n")
    rc = bp.main(["--model", str(args.stage), "--out", str(args.out),
                  "--tp", str(plan["tp_size"]), "--plan-json", str(effective_plan),
                  "--ignore-unused-nonreplicated", "--workers", str(args.workers),
                  "--digest-chunk-mib", str(args.digest_chunk_mib),
                  "--build-unix", str(args.build_unix)])
    if rc:
        return rc
    run = calibration / "macaq_iu8_run.json"
    source_index = source / "model.safetensors.index.json"
    provenance = {
        "builder": "tools/pack/macaq_iu8_export.py",
        "source": str(source),
        "source_index_sha256": file_sha256(source_index) if source_index.exists() else None,
        "calibration": str(calibration),
        "calibration_run_sha256": file_sha256(run) if run.exists() else None,
        "plan_json_sha256": file_sha256(args.plan_json),
        "effective_plan_sha256": file_sha256(effective_plan),
        "format": iu8["format"],
        "w8_ops": iu8["w8_ops"],
        "packs": {},
    }
    for rank in range(int(plan["tp_size"])):
        name = f"rank{rank}.pack"
        provenance["packs"][name] = {
            "bytes": (args.out / name).stat().st_size,
            "sha256": file_sha256(args.out / name),
        }
    (args.out / "export_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
