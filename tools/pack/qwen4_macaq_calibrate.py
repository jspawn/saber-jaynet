#!/usr/bin/env python3
"""Layer-by-layer masked-Hessian MACaQ W4A8-iu8 calibrator for Qwen4-35B-A3B (`qwen4_moe`).

Produces `layer_00.safetensors` .. `layer_39.safetensors` matching `saber qwen4-macaq-pack`'s
exact tensor contract:
  - `had_t_in` (F32 [2048]), `moe.had_t_gu` (F32 [2048])
  - GDN layers:
      `gdn.in_proj_qkvz.i4` (I8 [12288, 2048]), `gdn.in_proj_qkvz.ws` (F32 [12288])
      `gdn.out_proj.{i8|i4}` (I8 [2048, 4096]), `gdn.out_proj.ws` (F32 [2, 2048])
      `had_t_out` (F32 [4096])
  - QSA layers:
      `attn.qkv.i4` (I8 [9216, 2048]), `attn.qkv.ws` (F32 [9216])
      `attn.o_proj.{i8|i4}` (I8 [2048, 4096]), `attn.o_proj.ws` (F32 [2, 2048])
      `had_t_o` (F32 [4096])
  - MoE (all 40 layers):
      `moe.experts.gate_up.i4` (I8 [256, 1024, 2048]), `moe.experts.gate_up.ws` (F32 [256, 1024])
      `moe.experts.down.i4` (I8 [256, 2048, 512]), `moe.experts.down.ws` (F32 [256, 2048]),
      `moe.experts.down.tdn` (F32 [256, 512])
      `moe.shared.gate_up.i4` (I8 [1024, 2048]), `moe.shared.gate_up.ws` (F32 [1024])
      `moe.shared.down.i4` (I8 [2048, 512]), `moe.shared.down.ws` (F32 [2048]),
      `moe.shared.down.tdn` (F32 [512])

Key features:
  - Assistant-token masking (`mask` from JayNet 10:90 dataset) on all Hessian accumulations.
  - Independent per-TP-rank Hessians & transforms for `out_proj` / `o_proj` (matching runtime TP2).
  - Exact per-expert routed Hessians (with shrinkage toward global `H_moe_in` for rare experts)
    and real-quantized `gate_up` -> SiLU -> `down` calibration.
  - Real-quantized activation propagation across layers (`l -> l+1`).
  - Dual-GPU parallel expert quantization across `cuda:0` and `cuda:1` when 2 GPUs are available.
  - Atomic per-layer checkpoints with `--resume`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from macaq_iu8_quant import (
    clip_search,
    flip_refine,
    hadamard32,
    rotate_hessian,
    shared_transform,
    weighted_error,
)
from qwen4_pt import (
    CheckpointShards,
    PleTable,
    build_rope_cache,
    gdn_forward,
    hc_combine,
    hc_mix,
    ple_forward,
    qsa_forward,
)


def atomic_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def quantize_unpacked(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    transform: torch.Tensor,
    *,
    bits: int,
    clip_minimum: float,
    clip_steps: int,
    flips: int,
    ridge: float,
    metric: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Run exact MACaQ W4/W8-iu8 quantization and return `(codes_i8, scale_f32, stats)`."""
    rotated = hadamard32(weight.float() / transform[None, :])
    if metric is None:
        metric = rotate_hessian(hessian, transform)
        if ridge > 0:
            metric = metric.clone()
            dmean = metric.diagonal().mean().clamp_min(1e-12)
            metric.diagonal().add_(ridge * dmean)
    diag = metric.diagonal()
    codes, scale = clip_search(rotated, diag, bits, clip_minimum, clip_steps)
    before = float(weighted_error(rotated, codes, scale, diag).sum().item())
    sweeps = flip_refine(codes, scale, rotated, metric, bits, flips)
    after = float(weighted_error(rotated, codes, scale, diag).sum().item())
    qmin, qmax = (-8, 7) if bits == 4 else (-127, 127)
    codes_i8 = codes.clamp(qmin, qmax).to(torch.int8).contiguous()
    stats = {
        "bits": bits,
        "sweeps": sweeps,
        "err_before": before,
        "err_after": after,
        "rel_drop": (before - after) / max(before, 1e-30),
    }
    return codes_i8, scale.float().contiguous(), stats


@torch.no_grad()
def qlinear_iu8(
    x: torch.Tensor,
    codes_i8: torch.Tensor,
    scale_f32: torch.Tensor,
    had_t: torch.Tensor,
) -> torch.Tensor:
    """Exact Saber MACaQ-iu8 linear forward (`had32 + sym int8 absmax/127 -> matmul -> bf16`)."""
    rotated = hadamard32(x.float() * had_t)
    act_scale = (rotated.abs().amax(dim=-1) / 127.0).clamp_min(1e-30)
    act_q = torch.round(rotated / act_scale.unsqueeze(-1)).clamp(-127.0, 127.0)
    # Matmul in FP32 (exact int32 dot product for int8 x int4/int8 up to K=4096)
    out = torch.matmul(act_q, codes_i8.float().T)
    out = (out * act_scale.unsqueeze(-1)) * scale_f32
    return out.to(torch.bfloat16)


@torch.no_grad()
def qlinear_tp2_colsplit(
    x: torch.Tensor,
    codes_i8: torch.Tensor,
    ws_2: torch.Tensor,
    had_t: torch.Tensor,
) -> torch.Tensor:
    """Exact TP2 column-split MACaQ-iu8 linear (rank 0 cols 0..K/2 + rank 1 cols K/2..K)."""
    half = x.shape[-1] // 2
    y0 = qlinear_iu8(x[:, :half], codes_i8[:, :half], ws_2[0], had_t[:half]).float()
    y1 = qlinear_iu8(x[:, half:], codes_i8[:, half:], ws_2[1], had_t[half:]).float()
    return (y0 + y1).to(torch.bfloat16)


@torch.no_grad()
def moe_forward_quantized(
    bi: torch.Tensor,
    w: dict[str, torch.Tensor],
    q: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Exact real-quantized MoE forward matching `moe_macfn3` kernels for error propagation."""
    t = bi.shape[0]
    router_logits = (bi @ w["mlp.gate.weight"].T).float()
    probs = F.softmax(router_logits, dim=-1)
    top_w, top_ids = torch.topk(probs, k=8, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    # Pre-quantize token activations once with shared moe.had_t_gu (matches macfn3_tok_hadi8)
    had_t_gu = q["moe.had_t_gu"]
    rot_in = hadamard32(bi.float() * had_t_gu)
    bi_s = (rot_in.abs().amax(dim=-1) / 127.0).clamp_min(1e-30)
    bi_q = torch.round(rot_in / bi_s.unsqueeze(-1)).clamp(-127.0, 127.0)  # [T, 2048] FP32

    e_gu_c = q["moe.experts.gate_up.i4"]  # [256, 1024, 2048] I8 on GPU
    e_gu_ws = q["moe.experts.gate_up.ws"]  # [256, 1024] F32
    e_dn_c = q["moe.experts.down.i4"]  # [256, 2048, 512] I8
    e_dn_ws = q["moe.experts.down.ws"]  # [256, 2048] F32
    e_dn_tdn = q["moe.experts.down.tdn"]  # [256, 512] F32

    out = torch.zeros(t, 2048, dtype=torch.float32, device=bi.device)
    flat_ids = top_ids.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(t, device=bi.device).repeat_interleave(8)
    order = torch.argsort(flat_ids, stable=True)
    sorted_ids = flat_ids[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]
    counts = torch.bincount(sorted_ids, minlength=256).tolist()

    pos = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        toks = sorted_tok[pos : pos + cnt]
        wts = sorted_w[pos : pos + cnt]
        pos += cnt
        gu = (torch.matmul(bi_q[toks], e_gu_c[e].float().T) * bi_s[toks].unsqueeze(-1)) * e_gu_ws[e]
        gu_bf = gu.to(torch.bfloat16).float()
        act = (F.silu(gu_bf[:, :512]) * gu_bf[:, 512:]).to(torch.bfloat16)
        y_e = qlinear_iu8(act, e_dn_c[e], e_dn_ws[e], e_dn_tdn[e]).float() * wts.unsqueeze(-1)
        out.index_add_(0, toks, y_e)

    # Shared expert
    sg = torch.sigmoid((bi @ w["mlp.shared_expert_gate.weight"].T).float())
    s_gu = (
        torch.matmul(bi_q, q["moe.shared.gate_up.i4"].float().T) * bi_s.unsqueeze(-1)
    ) * q["moe.shared.gate_up.ws"]
    s_gu_bf = s_gu.to(torch.bfloat16).float()
    s_act = (F.silu(s_gu_bf[:, :512]) * s_gu_bf[:, 512:]).to(torch.bfloat16)
    s_out = qlinear_iu8(
        s_act, q["moe.shared.down.i4"], q["moe.shared.down.ws"], q["moe.shared.down.tdn"]
    ).float()
    out = out + sg * s_out
    return out.to(torch.bfloat16)


def quantize_experts_range(
    e_range: range,
    dev: torch.device,
    bi_masked_cpu: torch.Tensor,
    top_ids_cpu: torch.Tensor,
    e_gu_cpu: torch.Tensor,
    e_dn_cpu: torch.Tensor,
    h_moe_global_cpu: torch.Tensor,
    moe_t_gu_cpu: torch.Tensor,
    args,
):
    """Quantize a contiguous slice of MoE experts on one GPU (`dev`)."""
    with torch.no_grad():
        bi_m = bi_masked_cpu.to(dev)
        top_ids = top_ids_cpu.to(dev)
        h_global = h_moe_global_cpu.to(dev)
        global_tr = float(h_global.diagonal().mean().item())
        had_t_gu = moe_t_gu_cpu.to(dev)

        # Pre-quantize masked input once for real-quantized gate_up -> silu -> down calibration
        rot_in = hadamard32(bi_m.float() * had_t_gu)
        bi_s = (rot_in.abs().amax(dim=-1) / 127.0).clamp_min(1e-30)
        bi_q = torch.round(rot_in / bi_s.unsqueeze(-1)).clamp(-127.0, 127.0)

        # Build inverted index: expert -> masked token indices
        n_tok = top_ids.shape[0]
        flat_ids = top_ids.reshape(-1)
        flat_tok = torch.arange(n_tok, device=dev).repeat_interleave(8)
        order = torch.argsort(flat_ids, stable=True)
        sorted_ids = flat_ids[order]
        sorted_tok = flat_tok[order]
        counts = torch.bincount(sorted_ids, minlength=256).tolist()
        starts = [0] * 256
        cur = 0
        for e in range(256):
            starts[e] = cur
            cur += counts[e]

        out_gu_c = {}
        out_gu_ws = {}
        out_dn_c = {}
        out_dn_ws = {}
        out_dn_tdn = {}
        stats_gu_sw = []
        stats_dn_sw = []
        min_cnt = 10**9

        for e in e_range:
            cnt = counts[e]
            min_cnt = min(min_cnt, cnt)
            w_gu = e_gu_cpu[e].to(dev)  # [1024, 2048] BF16
            w_dn = e_dn_cpu[e].to(dev)  # [2048, 512] BF16

            if cnt > 0:
                toks = sorted_tok[starts[e] : starts[e] + cnt]
                x_e = bi_m[toks].float()
                h_e = x_e.T @ x_e  # [2048, 2048]
                e_tr = float(h_e.diagonal().mean().item())
                # Smooth shrinkage toward global H_moe_in so rare experts stay well-conditioned
                lam = min(0.95, cnt / (cnt + 256.0))
                scale_g = e_tr / max(global_tr, 1e-12)
                h_blend = lam * h_e + (1.0 - lam) * scale_g * h_global
            else:
                toks = None
                h_blend = h_global

            gu_c, gu_ws, st_gu = quantize_unpacked(
                w_gu,
                h_blend,
                had_t_gu,
                bits=4,
                clip_minimum=args.clip_minimum,
                clip_steps=args.clip_steps,
                flips=args.moe_gu_flips,
                ridge=args.ridge,
            )
            stats_gu_sw.append(st_gu["sweeps"])

            # Real-quantized post-SiLU activations for this expert's down projection
            if cnt >= 16:
                gu_out = (torch.matmul(bi_q[toks], gu_c.float().T) * bi_s[toks].unsqueeze(-1)) * gu_ws
                gu_bf = gu_out.to(torch.bfloat16).float()
                act_e = (F.silu(gu_bf[:, :512]) * gu_bf[:, 512:]).to(torch.bfloat16).float()
                h_dn = act_e.T @ act_e  # [512, 512]
                t_dn = shared_transform([w_dn], h_dn, cnt, args.pre_alpha)
            else:
                # Extremely rare expert (<16 routed tokens): sample 1024 masked tokens as proxy
                sub = slice(0, min(1024, n_tok))
                gu_out = (torch.matmul(bi_q[sub], gu_c.float().T) * bi_s[sub].unsqueeze(-1)) * gu_ws
                gu_bf = gu_out.to(torch.bfloat16).float()
                act_e = (F.silu(gu_bf[:, :512]) * gu_bf[:, 512:]).to(torch.bfloat16).float()
                h_dn = act_e.T @ act_e
                t_dn = shared_transform([w_dn], h_dn, act_e.shape[0], args.pre_alpha)

            dn_c, dn_ws, st_dn = quantize_unpacked(
                w_dn,
                h_dn,
                t_dn,
                bits=4,
                clip_minimum=args.clip_minimum,
                clip_steps=args.clip_steps,
                flips=args.moe_dn_flips,
                ridge=args.ridge,
            )
            stats_dn_sw.append(st_dn["sweeps"])

            out_gu_c[e] = gu_c.cpu()
            out_gu_ws[e] = gu_ws.cpu()
            out_dn_c[e] = dn_c.cpu()
            out_dn_ws[e] = dn_ws.cpu()
            out_dn_tdn[e] = t_dn.cpu()

        return (
            out_gu_c,
            out_gu_ws,
            out_dn_c,
            out_dn_ws,
            out_dn_tdn,
            stats_gu_sw,
            stats_dn_sw,
            min_cnt,
        )


@torch.no_grad()
def calibrate_layer(
    layer: int,
    ltype: str,
    x_seqs: list[torch.Tensor],
    masks: list[torch.Tensor],
    ple_embs: list[torch.Tensor] | None,
    w: dict[str, torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    dev0: torch.device,
    dev1: torch.device | None,
    args,
) -> tuple[dict[str, torch.Tensor], dict]:
    t_start = time.perf_counter()
    n_seq = len(x_seqs)
    is_gdn = ltype == "linear_attention"

    # 1. Layer-1 PLE (if layer == 1) + Attn HC mix + masked H_in accumulation
    h_in = torch.zeros(2048, 2048, dtype=torch.float32, device=dev0)
    cnt_in = 0
    bi_attn_list: list[torch.Tensor] = []
    inj_attn_list: list[torch.Tensor] = []

    for i in range(n_seq):
        x = x_seqs[i].to(dev0)
        if layer == 1 and ple_embs is not None:
            x = ple_forward(x, ple_embs[i].to(dev0), w, eps=eps)
            x_seqs[i] = x.cpu()
        bi, inj = hc_mix(
            x,
            w["attn_hyper_connection.hc_norm.weight"],
            w["attn_hyper_connection.input_mix_weight_down.weight"],
            w["attn_hyper_connection.input_mix_weight_up.weight"],
            w["attn_hyper_connection.block_inject_weight.weight"],
            eps=eps,
        )
        m = masks[i].to(dev0)
        bm = bi[m].float()
        h_in.add_(bm.T @ bm)
        cnt_in += int(bm.shape[0])
        bi_attn_list.append(bi.cpu())
        inj_attn_list.append(inj.cpu())

    # 2. Quantize attn/GDN input projection (`in_proj_qkvz` or `attn.qkv`)
    if is_gdn:
        w_in = torch.cat(
            [w["linear_attn.in_proj_qkv.weight"], w["linear_attn.in_proj_z.weight"]], dim=0
        ).contiguous()  # [12288, 2048]
    else:
        w_in = torch.cat(
            [
                w["self_attn.q_proj.weight"],
                w["self_attn.k_proj.weight"],
                w["self_attn.v_proj.weight"],
            ],
            dim=0,
        ).contiguous()  # [9216, 2048]

    had_t_in = shared_transform([w_in], h_in, cnt_in, args.pre_alpha)
    in_c, in_ws, st_in = quantize_unpacked(
        w_in,
        h_in,
        had_t_in,
        bits=args.in_bits,
        clip_minimum=args.clip_minimum,
        clip_steps=args.clip_steps,
        flips=args.dense_flips,
        ridge=args.ridge,
    )
    del h_in, w_in

    # 3. Propagate through REAL-QUANTIZED input proj + GDN/QSA core to capture per-TP-rank H_out
    h_out_r0 = torch.zeros(2048, 2048, dtype=torch.float32, device=dev0)
    h_out_r1 = torch.zeros(2048, 2048, dtype=torch.float32, device=dev0)
    gated_list: list[torch.Tensor] = []

    def lin_in_q(bi_dev: torch.Tensor) -> torch.Tensor:
        return qlinear_iu8(bi_dev, in_c, in_ws, had_t_in)

    for i in range(n_seq):
        bi = bi_attn_list[i].to(dev0)
        m = masks[i].to(dev0)
        captured: list[torch.Tensor] = []
        if is_gdn:
            gdn_forward(
                bi,
                w,
                lin_qkvz=lin_in_q,
                lin_out=lambda g: torch.empty(0, device=dev0),
                capture_out_in=captured.append,
                eps=eps,
            )
        else:
            qsa_forward(
                bi,
                w,
                cos,
                sin,
                lin_qkv=lin_in_q,
                lin_o=lambda g: torch.empty(0, device=dev0),
                capture_o_in=captured.append,
                eps=eps,
            )
        gated = captured[0]  # [T, 4096] BF16
        gm = gated[m].float()
        h_out_r0.add_(gm[:, :2048].T @ gm[:, :2048])
        h_out_r1.add_(gm[:, 2048:].T @ gm[:, 2048:])
        gated_list.append(gated.cpu())

    del bi_attn_list

    # 4. Quantize `out_proj` / `o_proj` independently per TP2 rank (cols 0..2048, cols 2048..4096)
    w_out = w["linear_attn.out_proj.weight"] if is_gdn else w["self_attn.o_proj.weight"]  # [2048, 4096]
    t_out_r0 = shared_transform([w_out[:, :2048]], h_out_r0, cnt_in, args.pre_alpha)
    t_out_r1 = shared_transform([w_out[:, 2048:]], h_out_r1, cnt_in, args.pre_alpha)
    had_t_out = torch.cat([t_out_r0, t_out_r1], dim=0).contiguous()  # [4096]

    out_c0, out_ws0, st_o0 = quantize_unpacked(
        w_out[:, :2048],
        h_out_r0,
        t_out_r0,
        bits=args.out_bits,
        clip_minimum=args.clip_minimum,
        clip_steps=args.clip_steps,
        flips=args.dense_flips,
        ridge=args.ridge,
    )
    out_c1, out_ws1, st_o1 = quantize_unpacked(
        w_out[:, 2048:],
        h_out_r1,
        t_out_r1,
        bits=args.out_bits,
        clip_minimum=args.clip_minimum,
        clip_steps=args.clip_steps,
        flips=args.dense_flips,
        ridge=args.ridge,
    )
    out_c = torch.cat([out_c0, out_c1], dim=1).contiguous()  # [2048, 4096]
    out_ws = torch.stack([out_ws0, out_ws1], dim=0).contiguous()  # [2, 2048]
    del h_out_r0, h_out_r1

    t_attn = time.perf_counter() - t_start

    # 5. Propagate TP2-quantized attn output -> hc_combine -> mlp_hc -> collect masked bi_mlp & router IDs
    h_moe_in = torch.zeros(2048, 2048, dtype=torch.float32, device=dev0)
    bi_mlp_list: list[torch.Tensor] = []
    inj_mlp_list: list[torch.Tensor] = []
    bi_masked_chunks: list[torch.Tensor] = []
    top_ids_chunks: list[torch.Tensor] = []

    for i in range(n_seq):
        x = x_seqs[i].to(dev0)
        gated = gated_list[i].to(dev0)
        blk_attn = qlinear_tp2_colsplit(gated, out_c, out_ws, had_t_out)
        x = hc_combine(x, blk_attn, inj_attn_list[i].to(dev0))
        x_seqs[i] = x.cpu()

        bi_m, inj_m = hc_mix(
            x,
            w["mlp_hyper_connection.hc_norm.weight"],
            w["mlp_hyper_connection.input_mix_weight_down.weight"],
            w["mlp_hyper_connection.input_mix_weight_up.weight"],
            w["mlp_hyper_connection.block_inject_weight.weight"],
            eps=eps,
        )
        m = masks[i].to(dev0)
        bm = bi_m[m]  # [Tm, 2048] BF16
        bm_f = bm.float()
        h_moe_in.add_(bm_f.T @ bm_f)

        router_logits = (bm @ w["mlp.gate.weight"].T).float()
        top_ids = torch.topk(router_logits, k=8, dim=-1).indices.to(torch.int16)
        bi_masked_chunks.append(bm.cpu())
        top_ids_chunks.append(top_ids.cpu())
        bi_mlp_list.append(bi_m.cpu())
        inj_mlp_list.append(inj_m.cpu())

    del gated_list, inj_attn_list

    bi_masked_cpu = torch.cat(bi_masked_chunks, dim=0)  # [N_masked, 2048] BF16
    top_ids_cpu = torch.cat(top_ids_chunks, dim=0)  # [N_masked, 8] I16
    del bi_masked_chunks, top_ids_chunks

    # 6. Shared MoE GateUp transform (`moe.had_t_gu`) across all 256 routed + 1 shared expert
    e_gu = w["mlp.experts.gate_up_proj"]  # [256, 1024, 2048]
    e_dn = w["mlp.experts.down_proj"]  # [256, 2048, 512]
    s_gu = torch.cat(
        [w["mlp.shared_expert.gate_proj.weight"], w["mlp.shared_expert.up_proj.weight"]], dim=0
    ).contiguous()  # [1024, 2048]
    s_dn = w["mlp.shared_expert.down_proj.weight"]  # [2048, 512]

    all_gu_flat = torch.cat([e_gu.reshape(-1, 2048), s_gu], dim=0)
    moe_t_gu = shared_transform([all_gu_flat], h_moe_in, int(bi_masked_cpu.shape[0]), args.pre_alpha)
    del all_gu_flat

    # 7. Quantize shared expert (gate_up -> real-quantized silu -> down)
    s_gu_c, s_gu_ws, st_sgu = quantize_unpacked(
        s_gu,
        h_moe_in,
        moe_t_gu,
        bits=4,
        clip_minimum=args.clip_minimum,
        clip_steps=args.clip_steps,
        flips=args.dense_flips,
        ridge=args.ridge,
    )
    h_s_dn = torch.zeros(512, 512, dtype=torch.float32, device=dev0)
    for start in range(0, bi_masked_cpu.shape[0], 16384):
        bm = bi_masked_cpu[start : start + 16384].to(dev0)
        gu_q = qlinear_iu8(bm, s_gu_c, s_gu_ws, moe_t_gu).float()
        act_s = (F.silu(gu_q[:, :512]) * gu_q[:, 512:]).to(torch.bfloat16).float()
        h_s_dn.add_(act_s.T @ act_s)
    s_dn_tdn = shared_transform([s_dn], h_s_dn, int(bi_masked_cpu.shape[0]), args.pre_alpha)
    s_dn_c, s_dn_ws, st_sdn = quantize_unpacked(
        s_dn,
        h_s_dn,
        s_dn_tdn,
        bits=4,
        clip_minimum=args.clip_minimum,
        clip_steps=args.clip_steps,
        flips=args.dense_flips,
        ridge=args.ridge,
    )
    del h_s_dn

    # 8. Quantize 256 routed experts (parallel across GPU 0 & GPU 1 if available!)
    e_gu_cpu = e_gu.cpu()
    e_dn_cpu = e_dn.cpu()
    h_moe_cpu = h_moe_in.cpu()
    moe_t_gu_cpu = moe_t_gu.cpu()
    del h_moe_in

    if dev1 is not None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(
                quantize_experts_range,
                range(0, 128),
                dev0,
                bi_masked_cpu,
                top_ids_cpu,
                e_gu_cpu,
                e_dn_cpu,
                h_moe_cpu,
                moe_t_gu_cpu,
                args,
            )
            f1 = pool.submit(
                quantize_experts_range,
                range(128, 256),
                dev1,
                bi_masked_cpu,
                top_ids_cpu,
                e_gu_cpu,
                e_dn_cpu,
                h_moe_cpu,
                moe_t_gu_cpu,
                args,
            )
            r0 = f0.result()
            r1 = f1.result()
        parts = [r0, r1]
    else:
        parts = [
            quantize_experts_range(
                range(0, 256),
                dev0,
                bi_masked_cpu,
                top_ids_cpu,
                e_gu_cpu,
                e_dn_cpu,
                h_moe_cpu,
                moe_t_gu_cpu,
                args,
            )
        ]

    del bi_masked_cpu, top_ids_cpu, e_gu_cpu, e_dn_cpu, h_moe_cpu

    gu_c_all = torch.empty(256, 1024, 2048, dtype=torch.int8)
    gu_ws_all = torch.empty(256, 1024, dtype=torch.float32)
    dn_c_all = torch.empty(256, 2048, 512, dtype=torch.int8)
    dn_ws_all = torch.empty(256, 2048, dtype=torch.float32)
    dn_tdn_all = torch.empty(256, 512, dtype=torch.float32)
    gu_sw_all: list[int] = []
    dn_sw_all: list[int] = []
    min_exp_cnt = 10**9

    for p_gu_c, p_gu_ws, p_dn_c, p_dn_ws, p_dn_tdn, gsw, dsw, mcnt in parts:
        for e in p_gu_c:
            gu_c_all[e] = p_gu_c[e]
            gu_ws_all[e] = p_gu_ws[e]
            dn_c_all[e] = p_dn_c[e]
            dn_ws_all[e] = p_dn_ws[e]
            dn_tdn_all[e] = p_dn_tdn[e]
        gu_sw_all.extend(gsw)
        dn_sw_all.extend(dsw)
        min_exp_cnt = min(min_exp_cnt, mcnt)

    # 9. Build output safetensors dict matching `macaq_pack.rs`
    in_suf = f"i{args.in_bits}"
    out_suf = f"i{args.out_bits}"
    tensors: dict[str, torch.Tensor] = {
        "had_t_in": had_t_in.cpu().contiguous(),
        "moe.had_t_gu": moe_t_gu_cpu.contiguous(),
        "moe.experts.gate_up.i4": gu_c_all,
        "moe.experts.gate_up.ws": gu_ws_all,
        "moe.experts.down.i4": dn_c_all,
        "moe.experts.down.ws": dn_ws_all,
        "moe.experts.down.tdn": dn_tdn_all,
        "moe.shared.gate_up.i4": s_gu_c.cpu().contiguous(),
        "moe.shared.gate_up.ws": s_gu_ws.cpu().contiguous(),
        "moe.shared.down.i4": s_dn_c.cpu().contiguous(),
        "moe.shared.down.ws": s_dn_ws.cpu().contiguous(),
        "moe.shared.down.tdn": s_dn_tdn.cpu().contiguous(),
    }
    if is_gdn:
        tensors["had_t_out"] = had_t_out.cpu().contiguous()
        tensors[f"gdn.in_proj_qkvz.{in_suf}"] = in_c.cpu().contiguous()
        tensors["gdn.in_proj_qkvz.ws"] = in_ws.cpu().contiguous()
        tensors[f"gdn.out_proj.{out_suf}"] = out_c.cpu().contiguous()
        tensors["gdn.out_proj.ws"] = out_ws.cpu().contiguous()
    else:
        tensors["had_t_o"] = had_t_out.cpu().contiguous()
        tensors[f"attn.qkv.{in_suf}"] = in_c.cpu().contiguous()
        tensors["attn.qkv.ws"] = in_ws.cpu().contiguous()
        tensors[f"attn.o_proj.{out_suf}"] = out_c.cpu().contiguous()
        tensors["attn.o_proj.ws"] = out_ws.cpu().contiguous()

    # 10. Propagate real-quantized MoE outputs to next layer
    q_gpu = {
        "moe.had_t_gu": moe_t_gu.to(dev0),
        "moe.experts.gate_up.i4": gu_c_all.to(dev0),
        "moe.experts.gate_up.ws": gu_ws_all.to(dev0),
        "moe.experts.down.i4": dn_c_all.to(dev0),
        "moe.experts.down.ws": dn_ws_all.to(dev0),
        "moe.experts.down.tdn": dn_tdn_all.to(dev0),
        "moe.shared.gate_up.i4": s_gu_c.to(dev0),
        "moe.shared.gate_up.ws": s_gu_ws.to(dev0),
        "moe.shared.down.i4": s_dn_c.to(dev0),
        "moe.shared.down.ws": s_dn_ws.to(dev0),
        "moe.shared.down.tdn": s_dn_tdn.to(dev0),
    }
    for i in range(n_seq):
        bi_m = bi_mlp_list[i].to(dev0)
        blk_moe = moe_forward_quantized(bi_m, w, q_gpu)
        x = hc_combine(x_seqs[i].to(dev0), blk_moe, inj_mlp_list[i].to(dev0))
        x_seqs[i] = x.cpu()
    del q_gpu, bi_mlp_list, inj_mlp_list

    elapsed = time.perf_counter() - t_start
    report = {
        "layer": layer,
        "type": ltype,
        "elapsed_s": round(elapsed, 2),
        "attn_s": round(t_attn, 2),
        "masked_tokens": cnt_in,
        "in_proj": st_in,
        "out_proj_r0": st_o0,
        "out_proj_r1": st_o1,
        "shared_gu": st_sgu,
        "shared_dn": st_sdn,
        "moe_gu_mean_sweeps": round(sum(gu_sw_all) / len(gu_sw_all), 1),
        "moe_dn_mean_sweeps": round(sum(dn_sw_all) / len(dn_sw_all), 1),
        "min_expert_tokens": min_exp_cnt,
    }
    return tensors, report


@torch.no_grad()
def propagate_resumed_layer(
    layer: int,
    ltype: str,
    x_seqs: list[torch.Tensor],
    ple_embs: list[torch.Tensor] | None,
    w: dict[str, torch.Tensor],
    cal_path: Path,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    dev0: torch.device,
) -> None:
    """Fast-forward `x_seqs` through an already-calibrated layer on `--resume`."""
    st = load_file(str(cal_path), device=str(dev0))
    is_gdn = ltype == "linear_attention"
    had_t_in = st["had_t_in"]
    if is_gdn:
        in_c = st["gdn.in_proj_qkvz.i8"] if "gdn.in_proj_qkvz.i8" in st else st["gdn.in_proj_qkvz.i4"]
        in_ws = st["gdn.in_proj_qkvz.ws"]
        out_c = st["gdn.out_proj.i8"] if "gdn.out_proj.i8" in st else st["gdn.out_proj.i4"]
        out_ws = st["gdn.out_proj.ws"]
        had_t_out = st["had_t_out"]
    else:
        in_c = st["attn.qkv.i8"] if "attn.qkv.i8" in st else st["attn.qkv.i4"]
        in_ws = st["attn.qkv.ws"]
        out_c = st["attn.o_proj.i8"] if "attn.o_proj.i8" in st else st["attn.o_proj.i4"]
        out_ws = st["attn.o_proj.ws"]
        had_t_out = st["had_t_o"]

    for i in range(len(x_seqs)):
        x = x_seqs[i].to(dev0)
        if layer == 1 and ple_embs is not None:
            x = ple_forward(x, ple_embs[i].to(dev0), w, eps=eps)
        bi, inj = hc_mix(
            x,
            w["attn_hyper_connection.hc_norm.weight"],
            w["attn_hyper_connection.input_mix_weight_down.weight"],
            w["attn_hyper_connection.input_mix_weight_up.weight"],
            w["attn_hyper_connection.block_inject_weight.weight"],
            eps=eps,
        )
        if is_gdn:
            blk = gdn_forward(
                bi,
                w,
                lin_qkvz=lambda a: qlinear_iu8(a, in_c, in_ws, had_t_in),
                lin_out=lambda g: qlinear_tp2_colsplit(g, out_c, out_ws, had_t_out),
                eps=eps,
            )
        else:
            blk = qsa_forward(
                bi,
                w,
                cos,
                sin,
                lin_qkv=lambda a: qlinear_iu8(a, in_c, in_ws, had_t_in),
                lin_o=lambda g: qlinear_tp2_colsplit(g, out_c, out_ws, had_t_out),
                eps=eps,
            )
        x = hc_combine(x, blk, inj)
        bi_m, inj_m = hc_mix(
            x,
            w["mlp_hyper_connection.hc_norm.weight"],
            w["mlp_hyper_connection.input_mix_weight_down.weight"],
            w["mlp_hyper_connection.input_mix_weight_up.weight"],
            w["mlp_hyper_connection.block_inject_weight.weight"],
            eps=eps,
        )
        blk_moe = moe_forward_quantized(bi_m, w, st)
        x = hc_combine(x, blk_moe, inj_m)
        x_seqs[i] = x.cpu()
    del st


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=Path("/srv/models/Qwen/Qwen4-35B-A3B"))
    ap.add_argument(
        "--ple-dir",
        type=Path,
        default=Path("/srv/models/saber-models/saber-packs/qwen4-35b-a3b-mxfp4-w4a8/ple"),
    )
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--in-bits", type=int, default=4, choices=(4, 8))
    ap.add_argument("--out-bits", type=int, default=8, choices=(4, 8))
    ap.add_argument("--dense-flips", type=int, default=512)
    ap.add_argument("--moe-gu-flips", type=int, default=256)
    ap.add_argument("--moe-dn-flips", type=int, default=128)
    ap.add_argument("--clip-minimum", type=float, default=0.5)
    ap.add_argument("--clip-steps", type=int, default=25)
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--pre-alpha", type=float, default=0.75)
    ap.add_argument("--stop-layer", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--single-gpu", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev0 = torch.device("cuda:0")
    dev1 = None
    if not args.single_gpu and torch.cuda.device_count() >= 2:
        name1 = torch.cuda.get_device_name(1)
        if "Radeon" in name1 or "R9700" in name1 or "AMD" in name1:
            dev1 = torch.device("cuda:1")
    torch.backends.cuda.matmul.allow_tf32 = False

    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    seqs = ds["sequences"]
    masks = [s["mask"].bool() for s in seqs]
    max_len = max(int(s["input_ids"].numel()) for s in seqs)
    total_tok = sum(int(s["input_ids"].numel()) for s in seqs)
    total_msk = sum(int(m.sum().item()) for m in masks)

    print(
        f"Qwen4 MACaQ W4A8-iu8 Calibration: {len(seqs)} seqs, {total_tok} total / {total_msk} masked tokens, "
        f"in=W{args.in_bits}, out=W{args.out_bits}, GPUs={dev0}" + (f"+{dev1}" if dev1 else ""),
        flush=True,
    )

    shards = CheckpointShards(args.checkpoint)
    layer_types = shards.tc["layer_types"]
    n_layers = len(layer_types)
    stop = n_layers if args.stop_layer is None else min(args.stop_layer, n_layers)
    eps = float(shards.tc.get("rms_norm_eps", 1e-6))

    # Build initial 4-stream HC states from embeddings + pre-gather Layer-1 PLE embeddings
    t0 = time.perf_counter()
    emb_w = shards.get("model.language_model.embed_tokens.weight", "cpu")
    x_seqs = [
        emb_w[s["input_ids"]].unsqueeze(1).expand(-1, 4, -1).contiguous() for s in seqs
    ]
    del emb_w

    ple_cache = args.dataset.with_suffix(".ple_cache.pt")
    if ple_cache.is_file():
        ple_embs = torch.load(ple_cache, map_location="cpu", weights_only=False)
    else:
        ple_table = PleTable(shards, args.ple_dir, layer=1)
        ple_embs = [ple_table.gather(s["input_ids"]) for s in seqs]
        ple_table.close()
        del ple_table
        torch.save(ple_embs, ple_cache)
    gc.collect()
    print(f"Prepared embeddings + Layer-1 PLE table in {time.perf_counter() - t0:.1f}s.", flush=True)

    cos, sin = build_rope_cache(max_len + 16, dev0)
    run_started = time.perf_counter()

    for l in range(stop):
        ltype = layer_types[l]
        cal_path = args.out_dir / f"layer_{l:02d}.safetensors"
        rep_path = args.out_dir / f"layer_{l:02d}.json"
        w = shards.load_layer(l, dev0)

        if args.resume and cal_path.is_file() and rep_path.is_file():
            t_r = time.perf_counter()
            propagate_resumed_layer(
                l, ltype, x_seqs, ple_embs if l == 1 else None, w, cal_path, cos, sin, eps, dev0
            )
            print(f"layer {l:02d}/{stop} ({ltype[:4]}): RESUMED in {time.perf_counter() - t_r:.1f}s", flush=True)
        else:
            tensors, report = calibrate_layer(
                l,
                ltype,
                x_seqs,
                masks,
                ple_embs if l == 1 else None,
                w,
                cos,
                sin,
                eps,
                dev0,
                dev1,
                args,
            )
            tmp = cal_path.with_suffix(".tmp")
            save_file(
                tensors,
                str(tmp),
                metadata={
                    "format": "qwen4_macaq_iu8/1",
                    "layer": str(l),
                    "type": ltype,
                    "producer": "tools/pack/qwen4_macaq_calibrate.py",
                },
            )
            os.replace(tmp, cal_path)
            report["sha256"] = file_sha256(cal_path)
            atomic_json(rep_path, report)
            rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
            print(
                f"layer {l:02d}/{stop} ({ltype[:4]}): {report['elapsed_s']:.1f}s "
                f"(attn={report['attn_s']:.1f}s, in_sw={report['in_proj']['sweeps']}, "
                f"o_sw={report['out_proj_r0']['sweeps']}/{report['out_proj_r1']['sweeps']}, "
                f"moe_sw={report['moe_gu_mean_sweeps']}/{report['moe_dn_mean_sweeps']}, "
                f"min_exp={report['min_expert_tokens']}, max_rss={rss_gb:.2f}GiB)",
                flush=True,
            )
            del tensors

        if l == 1:
            ple_embs = None  # Free ~640 MB once Layer 1 is done
        del w
        gc.collect()
        torch.cuda.empty_cache()
        if dev1 is not None:
            with torch.cuda.device(dev1):
                torch.cuda.empty_cache()

    total_s = time.perf_counter() - run_started
    print(f"Done calibrating {stop}/{n_layers} layers in {total_s / 60:.1f} min -> {args.out_dir}", flush=True)
    shards.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
