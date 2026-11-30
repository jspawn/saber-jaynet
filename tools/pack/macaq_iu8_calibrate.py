#!/usr/bin/env python3
"""Calibrate a Qwen3.8-27B-family BF16 checkpoint for Saber MACaQ-W4A8-iu8.

This is an experimental, layer-local adapter around MACaQ's official ``text_stream.Streamer``.
It includes every decoder linear (including GDN's small a/b gates), shares one transform among
linears reading the same activation, applies Saber's f32 Hadamard law, performs per-row clipping
and full-Hessian flip refinement, then propagates real-quantized outputs to the next layer.

CPU is the compatibility default. ROCm PyTorch uses the usual ``cuda`` device spelling. Outputs
are one checksummed safetensors file per layer; ``--resume`` verifies the identical run config and
completed artifact hashes before continuing. No existing checkpoint or pack is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from macaq_iu8_quant import SaberIu8Linear, quantize, rotate_hessian, shared_transform

PINNED_MACAQ = "a8c6c4756a47aaf05eadddbfb04249a128bc483b"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def projection_site(name: str) -> str:
    if name in ("linear_attn.out_proj", "self_attn.o_proj"):
        return "out"
    if name == "mlp.down_proj":
        return "down"
    if name in ("mlp.gate_proj", "mlp.up_proj"):
        return "gu"
    return "in"


def projections(block: nn.Module):
    return {name: module for name, module in block.named_modules() if isinstance(module, nn.Linear)}


def calibrate(stream, block):
    targets = projections(block)
    site_dims = {}
    for name, module in targets.items():
        site = projection_site(name)
        if site in site_dims and site_dims[site] != module.in_features:
            raise RuntimeError(f"site {site} input dim mismatch: {site_dims[site]} vs {module.in_features}")
        site_dims[site] = module.in_features
    hessians = {site: torch.zeros(dim, dim, dtype=torch.float32, device=stream.dev)
                for site, dim in site_dims.items()}
    counts = {name: 0 for name in targets}
    handles = []
    shared = {}
    seen_site = {}

    def capture(name, site):
        def hook(module, args):
            x = args[0].detach().reshape(-1, module.in_features)
            key = (x.data_ptr(), tuple(x.shape), x.stride())
            if site not in seen_site:
                seen_site[site] = key
                if key not in shared:
                    shared[key] = (x, x.float().T @ x.float())
                hessians[site].add_(shared[key][1])
            elif seen_site[site] != key:
                raise RuntimeError(f"site {site} received different activations for {name}")
            counts[name] += len(x)
        return hook

    for name, module in targets.items():
        handles.append(module.register_forward_pre_hook(capture(name, projection_site(name))))
    try:
        with torch.inference_mode():
            for args, kwargs in stream.cached:
                shared.clear()
                seen_site.clear()
                block(*stream._args(args), **kwargs)
    finally:
        for handle in handles:
            handle.remove()
        shared.clear()
        seen_site.clear()
    missing = [name for name, count in counts.items() if not count]
    if missing:
        raise RuntimeError(f"projections received no calibration inputs: {missing}")
    return targets, hessians, counts


def set_module(root: nn.Module, name: str, replacement: nn.Module) -> None:
    parent = root
    pieces = name.split(".")
    for piece in pieces[:-1]:
        parent = getattr(parent, piece)
    setattr(parent, pieces[-1], replacement)


def w8_modules(spec: str) -> set[str]:
    path, variant = spec.rsplit(":", 1)
    value = json.loads(Path(path).read_text())
    table = value[variant]["w8"]
    roles = {
        "out": "linear_attn.out_proj",
        "o": "self_attn.o_proj",
        "down": "mlp.down_proj",
        "a": "linear_attn.in_proj_a",
        "b": "linear_attn.in_proj_b",
    }
    return {f"{layer}.{roles[role]}" for layer, sites in table.items() for role in sites}


def quantize_layer(index: int, stream, block, args, promoted: set[str]):
    targets, hessians, counts = calibrate(stream, block)
    prefix = f"model.language_model.layers.{index}."
    grouped = {}
    for name in targets:
        grouped.setdefault(projection_site(name), []).append(name)
    tensors = {}
    inventory = []
    for site, names in sorted(grouped.items()):
        first = names[0]
        site_hessian = hessians.pop(site)
        transform = shared_transform([targets[name].weight for name in names],
                                     site_hessian, counts[first], args.pre_alpha)
        tensors[f"{prefix}macaq_had32.{site}_t"] = transform.detach().cpu().contiguous()
        metric = rotate_hessian(site_hessian, transform)
        if args.ridge > 0:
            metric.diagonal().add_(args.ridge * metric.diagonal().mean())
        del site_hessian
        for name in names:
            old = targets[name]
            bits = 8 if f"{index}.{name}" in promoted else 4
            started = time.perf_counter()
            packed, scale, stats = quantize(
                old.weight, metric, counts[name], transform, bits,
                args.clip_minimum, args.clip_steps, args.flips, args.ridge,
                metric=metric)
            suffix = f"weight_i{bits}"
            tensors[prefix + name + "." + suffix] = packed.cpu()
            tensors[prefix + name + "." + suffix + "_scale"] = scale.cpu().contiguous()
            replacement = SaberIu8Linear(packed, scale, transform, bits, old.bias)
            set_module(block, name, replacement)
            stats.update(name=prefix + name + "." + suffix, site=site,
                         elapsed_seconds=time.perf_counter() - started)
            inventory.append(stats)
            print(f"layer {index:02d} {name}: W{bits}, {stats['flip_sweeps']} sweeps, "
                  f"{stats['elapsed_seconds']:.1f}s", flush=True)
        del transform, metric
    del targets, hessians, counts
    return tensors, inventory


def artifact_paths(output: Path, index: int):
    return output / f"layer-{index:03d}.safetensors", output / f"layer-{index:03d}.json"


def save_layer(output: Path, index: int, tensors, inventory) -> None:
    path, report = artifact_paths(output, index)
    temporary = path.with_suffix(".tmp")
    save_file(tensors, str(temporary), metadata={
        "format": "pt", "producer": "tools/pack/macaq_iu8_calibrate.py", "layer": str(index)})
    os.replace(temporary, path)
    atomic_json(report, {"layer": index, "sha256": file_sha256(path), "projections": inventory})


def load_layer(stream, block, output: Path, index: int, device) -> None:
    path, report_path = artifact_paths(output, index)
    report = json.loads(report_path.read_text())
    if file_sha256(path) != report["sha256"]:
        raise RuntimeError(f"resume checksum mismatch: {path}")
    tensors = load_file(str(path), device="cpu")
    prefix = f"model.language_model.layers.{index}."
    for name, old in projections(block).items():
        candidates = [bits for bits in (4, 8) if prefix + name + f".weight_i{bits}" in tensors]
        if len(candidates) != 1:
            raise RuntimeError(f"{path}: {name} has calibrated forms {candidates}")
        bits = candidates[0]
        stem = prefix + name + f".weight_i{bits}"
        site = projection_site(name)
        replacement = SaberIu8Linear(
            tensors[stem].to(device), tensors[stem + "_scale"].to(device),
            tensors[f"{prefix}macaq_had32.{site}_t"].to(device), bits, old.bias)
        set_module(block, name, replacement)
    print(f"layer {index:02d}: resumed {path.name} ({len(tensors)} tensors)", flush=True)


def run_config(args, source: Path) -> dict:
    index = source / "model.safetensors.index.json"
    return {
        "version": 1,
        "source": str(source),
        "source_index_sha256": file_sha256(index),
        "calibration": str(args.calibration.resolve()),
        "calibration_sha256": file_sha256(args.calibration),
        "macaq_source": str(args.macaq_source.resolve()),
        "macaq_revision": args.macaq_revision,
        "device_type": torch.device(args.device).type,
        "tokens": args.tokens,
        "chunk": args.chunk,
        "flips": args.flips,
        "clip_minimum": args.clip_minimum,
        "clip_steps": args.clip_steps,
        "ridge": args.ridge,
        "pre_alpha": args.pre_alpha,
        "hadamard": "saber-f32-butterfly-32-normalize-last",
        "activation": "symmetric-int8-absmax-127",
        "seed": args.seed,
        "w8": args.w8,
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "transformers", "safetensors", "accelerate", "numpy")},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--macaq-source", type=Path, required=True)
    parser.add_argument("--macaq-revision", default=PINNED_MACAQ)
    parser.add_argument("--w8", required=True, help="presets.json:VARIANT")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--flips", type=int, default=512)
    parser.add_argument("--clip-minimum", type=float, default=.5)
    parser.add_argument("--clip-steps", type=int, default=25)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--pre-alpha", type=float, default=.75)
    parser.add_argument("--seed", type=int, default=617029)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--stop-layer", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if min(args.tokens, args.chunk, args.clip_steps, args.threads) < 1 or args.flips < 0:
        parser.error("token/chunk/clip/thread counts must be positive and flips nonnegative")
    revision = subprocess.check_output(
        ["git", "-C", str(args.macaq_source), "rev-parse", "HEAD"], text=True).strip()
    if revision != args.macaq_revision:
        raise SystemExit(f"MACaQ revision {revision} != required {args.macaq_revision}")
    sys.path.insert(0, str(args.macaq_source.resolve() / "quantize"))
    from text_stream import Streamer

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA/ROCm device requested but torch.cuda.is_available() is false")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
    source = args.source.resolve()
    output = args.output.resolve()
    config = run_config(args, source)
    if args.resume:
        previous = json.loads((output / "run_config.json").read_text())
        if previous != config:
            raise SystemExit("resume config differs; choose a fresh output or the original arguments")
    elif output.exists() and any(output.iterdir()):
        raise SystemExit(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "run_config.json", config)
    promoted = w8_modules(args.w8)
    started = time.perf_counter()
    stream = Streamer(str(source), device, args.tokens, args.chunk, str(args.calibration))
    stop = stream.n_layers if args.stop_layer is None else min(args.stop_layer, stream.n_layers)
    print(f"calibrating {source.name}: {stream.T} tokens, {stop}/{stream.n_layers} layers, "
          f"device {device}, MACaQ {revision}", flush=True)
    for index in range(stop):
        block = stream.load_block(index)
        path, report = artifact_paths(output, index)
        if args.resume and path.exists():
            if not report.exists():
                raise RuntimeError(f"partial resume artifact: {path} has no report json")
            load_layer(stream, block, output, index, device)
        else:
            if args.resume and report.exists():
                raise RuntimeError(f"partial resume artifact: {report} has no safetensors")
            tensors, inventory = quantize_layer(index, stream, block, args, promoted)
            save_layer(output, index, tensors, inventory)
            del tensors, inventory
        stream.forward_all(block, keep=True)
        del block
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"completed layer {index + 1}/{stop}", flush=True)
    reports = []
    for index in range(stop):
        _, path = artifact_paths(output, index)
        reports.extend(json.loads(path.read_text())["projections"])
    atomic_json(output / "macaq_iu8_run.json", {
        "config": config, "complete": stop == stream.n_layers, "layers_completed": stop,
        "projections": reports, "elapsed_seconds": time.perf_counter() - started,
    })
    stream.shards.close()
    print(f"saved {len(reports)} calibrated projections to {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
