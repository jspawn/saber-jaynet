#!/usr/bin/env python3
"""Phase-4 End-to-End Masked-KL Refinement (`JayNet-NARI`) for Qwen4-35B-A3B MACaQ W4A8-iu8.

Freezes all MACaQ `i4`/`i8` integer weight codes and Hadamard transforms `had_t_*`/`tdn`, and
jointly optimizes FP32 row scales (`ws`), Hyper-Connection / QSA / GDN RMSNorms, and GDN
(`A_log`, `dt_bias`, `conv1d.weight`) end-to-end across all 40 layers via gradient checkpointing
split across 2x R9700 GPUs (layers 0..19 on `cuda:0`, layers 20..39 + `lm_head` on `cuda:1`).

Objective:
  Exact masked top-64 + tail-residual KL divergence `KL(P_BF16 || P_MACaQ)` on the 10:90
  JayNet-Brain dataset (assistant tokens only on agent eval traces, all tokens on general split),
  with zero-centered delta parameterization + AdamW proximal weight decay toward the Phase-2
  initialization and held-out validation gating on `jaynet_val_kl.pt`.

Outputs:
  `--out-dir/layer_{00..39}.safetensors` + `globals.safetensors` ready for:
    `saber qwen4-macaq-pack ... --nari-override <out-dir>`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from macaq_iu8_quant import HAD32_INV
from qwen4_pt import (
    CheckpointShards,
    PleTable,
    apply_partial_rope_neox,
    build_rope_cache,
    chunk_gated_delta_rule,
    hc_combine,
    hc_mix,
    ple_forward,
    rms_norm_zero_centered,
)


# --------------------------------------------------------------------------- Nibble packing & STE

def pack_i4(codes: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 `[-8, 7]` tensor `[..., K]` (even K) into `uint8` `[..., K//2]`."""
    c = (codes.to(torch.int16).clamp(-8, 7) + 8).to(torch.uint8)
    lo = c[..., 0::2]
    hi = c[..., 1::2]
    return (lo | (hi << 4)).contiguous()


def unpack_i4_bf16(packed: torch.Tensor) -> torch.Tensor:
    """Unpack `uint8` `[..., K//2]` to exact BF16 signed integers in `[-8, 7]`."""
    lo = (packed & 0x0F).to(torch.bfloat16) - 8.0
    hi = (packed >> 4).to(torch.bfloat16) - 8.0
    return torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], -1)


def hadamard32_diff(x: torch.Tensor) -> torch.Tensor:
    """Differentiable Saber block-32 Sylvester Hadamard transform (normalize last)."""
    orig = x.shape
    out = x.reshape(*orig[:-1], orig[-1] // 32, 32)
    for stage in (1, 2, 4, 8, 16):
        pairs = out.reshape(*out.shape[:-1], 32 // (2 * stage), 2, stage)
        lo = pairs[..., 0, :]
        hi = pairs[..., 1, :]
        out = torch.stack([lo + hi, lo - hi], dim=-2).reshape(*out.shape[:-1], 32)
    return out.reshape(orig) * HAD32_INV


def quantize_act_ste(x: torch.Tensor, had_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Had32 + symmetric INT8 STE quantization matching `qlinear_iu8`."""
    rot = hadamard32_diff(x.float() * had_t)
    act_s = (rot.detach().abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-30)
    q = rot / act_s
    q_ste = q + (torch.round(q).clamp(-127.0, 127.0) - q).detach()
    return q_ste.to(torch.bfloat16), act_s


def qlinear_ste(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    is_w8: bool,
    ws_eff: torch.Tensor,
    had_t: torch.Tensor,
) -> torch.Tensor:
    q_bf, act_s = quantize_act_ste(x, had_t)
    w_bf = w_packed.to(torch.bfloat16) if is_w8 else unpack_i4_bf16(w_packed)
    out = (torch.matmul(q_bf, w_bf.T).float() * act_s) * ws_eff
    return out.to(torch.bfloat16)


def qlinear_tp2_ste(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    is_w8: bool,
    ws_2_eff: torch.Tensor,
    had_t: torch.Tensor,
) -> torch.Tensor:
    half = x.shape[-1] // 2
    p_half = half if is_w8 else half // 2
    y0 = qlinear_ste(x[:, :half], w_packed[:, :p_half], is_w8, ws_2_eff[0], had_t[:half]).float()
    y1 = qlinear_ste(x[:, half:], w_packed[:, p_half:], is_w8, ws_2_eff[1], had_t[half:]).float()
    return (y0 + y1).to(torch.bfloat16)


# --------------------------------------------------------------------------- Per-layer module

class Qwen4RefinableLayer(nn.Module):
    """One Qwen4 layer with frozen packed `i4`/`i8` codes and FP32 trainable delta overrides."""

    def __init__(self, layer: int, ltype: str, w: dict[str, torch.Tensor], st: dict[str, torch.Tensor], eps: float):
        super().__init__()
        self.layer = layer
        self.ltype = ltype
        self.is_gdn = ltype == "linear_attention"
        self.eps = eps

        # Register frozen HC weights + trainable delta on hc_norm
        for blk in ("attn_hyper_connection", "mlp_hyper_connection"):
            self.register_buffer(f"{blk}_hc_norm_init", w[f"{blk}.hc_norm.weight"].float())
            setattr(self, f"{blk}_hc_norm_delta", nn.Parameter(torch.zeros(8192, dtype=torch.float32)))
            self.register_buffer(f"{blk}_wdn", w[f"{blk}.input_mix_weight_down.weight"])
            self.register_buffer(f"{blk}_wup", w[f"{blk}.input_mix_weight_up.weight"])
            self.register_buffer(f"{blk}_winj", w[f"{blk}.block_inject_weight.weight"])

        # Layer-1 PLE fixed BF16 weights
        self.has_ple = layer == 1
        if self.has_ple:
            for k in (
                "ple.key_proj.weight",
                "ple.value_proj.weight",
                "ple.norm_key.weight",
                "ple.norm_query.weight",
                "ple.norm_conv.weight",
                "ple.conv1d.weight",
            ):
                self.register_buffer(k.replace(".", "_"), w[k])

        # Dense attention / GDN
        self.register_buffer("had_t_in", st["had_t_in"].float())
        if self.is_gdn:
            self.in_w8 = "gdn.in_proj_qkvz.i8" in st
            in_raw = st["gdn.in_proj_qkvz.i8"] if self.in_w8 else st["gdn.in_proj_qkvz.i4"]
            self.register_buffer("in_codes", in_raw.contiguous() if self.in_w8 else pack_i4(in_raw))
            self.register_buffer("in_ws_init", st["gdn.in_proj_qkvz.ws"].float())
            self.in_ws_logd = nn.Parameter(torch.zeros_like(self.in_ws_init))

            self.out_w8 = "gdn.out_proj.i8" in st
            out_raw = st["gdn.out_proj.i8"] if self.out_w8 else st["gdn.out_proj.i4"]
            self.register_buffer("out_codes", out_raw.contiguous() if self.out_w8 else pack_i4(out_raw))
            self.register_buffer("out_ws_init", st["gdn.out_proj.ws"].float())
            self.out_ws_logd = nn.Parameter(torch.zeros_like(self.out_ws_init))
            self.register_buffer("had_t_out", st["had_t_out"].float())

            self.register_buffer("gdn_in_a", w["linear_attn.in_proj_a.weight"])
            self.register_buffer("gdn_in_b", w["linear_attn.in_proj_b.weight"])

            # Trainable GDN sensitivity params (exact NARI3 targets)
            self.register_buffer("gdn_conv_init", w["linear_attn.conv1d.weight"].float())
            self.gdn_conv_delta = nn.Parameter(torch.zeros_like(self.gdn_conv_init))
            self.register_buffer("gdn_alog_init", w["linear_attn.A_log"].float())
            self.gdn_alog_delta = nn.Parameter(torch.zeros_like(self.gdn_alog_init))
            self.register_buffer("gdn_dt_init", w["linear_attn.dt_bias"].float())
            self.gdn_dt_delta = nn.Parameter(torch.zeros_like(self.gdn_dt_init))
            self.register_buffer("gdn_norm_init", w["linear_attn.norm.weight"].float())
            self.gdn_norm_delta = nn.Parameter(torch.zeros_like(self.gdn_norm_init))
        else:
            self.in_w8 = "attn.qkv.i8" in st
            in_raw = st["attn.qkv.i8"] if self.in_w8 else st["attn.qkv.i4"]
            self.register_buffer("in_codes", in_raw.contiguous() if self.in_w8 else pack_i4(in_raw))
            self.register_buffer("in_ws_init", st["attn.qkv.ws"].float())
            self.in_ws_logd = nn.Parameter(torch.zeros_like(self.in_ws_init))

            self.out_w8 = "attn.o_proj.i8" in st
            out_raw = st["attn.o_proj.i8"] if self.out_w8 else st["attn.o_proj.i4"]
            self.register_buffer("out_codes", out_raw.contiguous() if self.out_w8 else pack_i4(out_raw))
            self.register_buffer("out_ws_init", st["attn.o_proj.ws"].float())
            self.out_ws_logd = nn.Parameter(torch.zeros_like(self.out_ws_init))
            self.register_buffer("had_t_o", st["had_t_o"].float())

            self.register_buffer("q_norm_init", w["self_attn.q_norm.weight"].float())
            self.q_norm_delta = nn.Parameter(torch.zeros_like(self.q_norm_init))
            self.register_buffer("k_norm_init", w["self_attn.k_norm.weight"].float())
            self.k_norm_delta = nn.Parameter(torch.zeros_like(self.k_norm_init))

        # MoE (256 routed + 1 shared, all W4 nibble-packed)
        self.register_buffer("router_w", w["mlp.gate.weight"])
        self.register_buffer("shared_gate_w", w["mlp.shared_expert_gate.weight"])
        self.register_buffer("moe_had_t_gu", st["moe.had_t_gu"].float())

        self.register_buffer("e_gu_codes", pack_i4(st["moe.experts.gate_up.i4"]))  # [256, 1024, 1024] u8
        self.register_buffer("e_gu_ws_init", st["moe.experts.gate_up.ws"].float())
        self.e_gu_ws_logd = nn.Parameter(torch.zeros_like(self.e_gu_ws_init))

        self.register_buffer("e_dn_codes", pack_i4(st["moe.experts.down.i4"]))  # [256, 2048, 256] u8
        self.register_buffer("e_dn_ws_init", st["moe.experts.down.ws"].float())
        self.e_dn_ws_logd = nn.Parameter(torch.zeros_like(self.e_dn_ws_init))
        self.register_buffer("e_dn_tdn", st["moe.experts.down.tdn"].float())

        self.register_buffer("s_gu_codes", pack_i4(st["moe.shared.gate_up.i4"]))
        self.register_buffer("s_gu_ws_init", st["moe.shared.gate_up.ws"].float())
        self.s_gu_ws_logd = nn.Parameter(torch.zeros_like(self.s_gu_ws_init))

        self.register_buffer("s_dn_codes", pack_i4(st["moe.shared.down.i4"]))
        self.register_buffer("s_dn_ws_init", st["moe.shared.down.ws"].float())
        self.s_dn_ws_logd = nn.Parameter(torch.zeros_like(self.s_dn_ws_init))
        self.register_buffer("s_dn_tdn", st["moe.shared.down.tdn"].float())

    def scale_params(self) -> list[nn.Parameter]:
        return [
            self.in_ws_logd,
            self.out_ws_logd,
            self.e_gu_ws_logd,
            self.e_dn_ws_logd,
            self.s_gu_ws_logd,
            self.s_dn_ws_logd,
        ]

    def norm_gdn_params(self) -> list[nn.Parameter]:
        out = [self.attn_hyper_connection_hc_norm_delta, self.mlp_hyper_connection_hc_norm_delta]
        if self.is_gdn:
            out.extend([self.gdn_conv_delta, self.gdn_alog_delta, self.gdn_dt_delta, self.gdn_norm_delta])
        else:
            out.extend([self.q_norm_delta, self.k_norm_delta])
        return out

    def export_overrides(self) -> dict[str, torch.Tensor]:
        """Export exact safetensors dict matching `saber qwen4-macaq-pack --nari-override`."""
        p = f"model.language_model.layers.{self.layer}"
        in_ws = (self.in_ws_init * torch.exp(self.in_ws_logd.clamp(-0.5, 0.5))).detach().float().cpu().contiguous()
        out_ws = (self.out_ws_init * torch.exp(self.out_ws_logd.clamp(-0.5, 0.5))).detach().float().cpu().contiguous()
        out: dict[str, torch.Tensor] = {
            f"{p}.attn_hyper_connection.hc_norm.weight": (
                self.attn_hyper_connection_hc_norm_init + self.attn_hyper_connection_hc_norm_delta
            ).detach().to(torch.bfloat16).cpu().contiguous(),
            f"{p}.mlp_hyper_connection.hc_norm.weight": (
                self.mlp_hyper_connection_hc_norm_init + self.mlp_hyper_connection_hc_norm_delta
            ).detach().to(torch.bfloat16).cpu().contiguous(),
            "moe.experts.gate_up.ws": (
                self.e_gu_ws_init * torch.exp(self.e_gu_ws_logd.clamp(-0.5, 0.5))
            ).detach().float().cpu().contiguous(),
            "moe.experts.down.ws": (
                self.e_dn_ws_init * torch.exp(self.e_dn_ws_logd.clamp(-0.5, 0.5))
            ).detach().float().cpu().contiguous(),
            "moe.shared.gate_up.ws": (
                self.s_gu_ws_init * torch.exp(self.s_gu_ws_logd.clamp(-0.5, 0.5))
            ).detach().float().cpu().contiguous(),
            "moe.shared.down.ws": (
                self.s_dn_ws_init * torch.exp(self.s_dn_ws_logd.clamp(-0.5, 0.5))
            ).detach().float().cpu().contiguous(),
        }
        if self.is_gdn:
            out["gdn.in_proj_qkvz.ws"] = in_ws
            out["gdn.out_proj.ws"] = out_ws
            out[f"{p}.linear_attn.norm.weight"] = (
                (self.gdn_norm_init + self.gdn_norm_delta).detach().to(torch.bfloat16).cpu().contiguous()
            )
            out[f"{p}.linear_attn.A_log"] = (
                (self.gdn_alog_init + self.gdn_alog_delta).detach().float().cpu().contiguous()
            )
            out[f"{p}.linear_attn.dt_bias"] = (
                (self.gdn_dt_init + self.gdn_dt_delta).detach().float().cpu().contiguous()
            )
            out[f"{p}.linear_attn.conv1d.weight"] = (
                (self.gdn_conv_init + self.gdn_conv_delta).detach().to(torch.bfloat16).cpu().contiguous()
            )
        else:
            out["attn.qkv.ws"] = in_ws
            out["attn.o_proj.ws"] = out_ws
            out[f"{p}.self_attn.q_norm.weight"] = (
                (self.q_norm_init + self.q_norm_delta).detach().to(torch.bfloat16).cpu().contiguous()
            )
            out[f"{p}.self_attn.k_norm.weight"] = (
                (self.k_norm_init + self.k_norm_delta).detach().to(torch.bfloat16).cpu().contiguous()
            )
        return out

    def _hc(self, x: torch.Tensor, blk: str) -> tuple[torch.Tensor, torch.Tensor]:
        nw = getattr(self, f"{blk}_hc_norm_init") + getattr(self, f"{blk}_hc_norm_delta")
        # Round to BF16 via STE so forward matches runtime BF16 norm exactly!
        nw_bf = nw + (nw.to(torch.bfloat16).float() - nw).detach()
        return hc_mix(
            x,
            nw_bf.to(torch.bfloat16),
            getattr(self, f"{blk}_wdn"),
            getattr(self, f"{blk}_wup"),
            getattr(self, f"{blk}_winj"),
            eps=self.eps,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ple_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t = x.shape[0]
        if self.has_ple and ple_emb is not None:
            pw = {
                "ple.key_proj.weight": self.ple_key_proj_weight,
                "ple.value_proj.weight": self.ple_value_proj_weight,
                "ple.norm_key.weight": self.ple_norm_key_weight,
                "ple.norm_query.weight": self.ple_norm_query_weight,
                "ple.norm_conv.weight": self.ple_norm_conv_weight,
                "ple.conv1d.weight": self.ple_conv1d_weight,
            }
            x = ple_forward(x, ple_emb, pw, eps=self.eps)

        # 1. Attn / GDN HC + core
        bi, inj = self._hc(x, "attn_hyper_connection")
        in_ws = self.in_ws_init * torch.exp(self.in_ws_logd.clamp(-0.5, 0.5))
        out_ws = self.out_ws_init * torch.exp(self.out_ws_logd.clamp(-0.5, 0.5))

        if self.is_gdn:
            qkvz = qlinear_ste(bi, self.in_codes, self.in_w8, in_ws, self.had_t_in)
            qkv, z = qkvz[:, :8192], qkvz[:, 8192:]
            a = (bi @ self.gdn_in_a.T).float()
            b = (bi @ self.gdn_in_b.T).float()

            cw = self.gdn_conv_init + self.gdn_conv_delta
            cw_ste = cw + (cw.to(torch.bfloat16).float() - cw).detach()
            qkv_t = F.pad(qkv.float().T.unsqueeze(0), (3, 0))
            conv = F.silu(F.conv1d(qkv_t, cw_ste, groups=8192).squeeze(0).T)

            q = conv[:, :2048].view(t, 16, 128)
            k = conv[:, 2048:4096].view(t, 16, 128)
            v = conv[:, 4096:8192].view(t, 32, 128)
            q = (q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + self.eps)) * (1.0 / math.sqrt(128.0))
            k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + self.eps)
            q = q.repeat_interleave(2, dim=1).transpose(0, 1).contiguous()
            k = k.repeat_interleave(2, dim=1).transpose(0, 1).contiguous()
            v = v.transpose(0, 1).contiguous()

            a_log = self.gdn_alog_init + self.gdn_alog_delta
            dt_bias = self.gdn_dt_init + self.gdn_dt_delta
            g = (-torch.exp(a_log) * F.softplus(a + dt_bias, threshold=20.0)).transpose(0, 1).contiguous()
            beta = torch.sigmoid(b).transpose(0, 1).contiguous()

            core = chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64).transpose(0, 1).contiguous()
            nw = self.gdn_norm_init + self.gdn_norm_delta
            nw_ste = nw + (nw.to(torch.bfloat16).float() - nw).detach()
            inv = torch.rsqrt(core.square().mean(dim=-1, keepdim=True) + self.eps)
            gated = ((core * inv) * nw_ste * torch.sigmoid(z.float().view(t, 32, 128))).to(torch.bfloat16).reshape(t, 4096)
            blk = qlinear_tp2_ste(gated, self.out_codes, self.out_w8, out_ws, self.had_t_out)
        else:
            qkv = qlinear_ste(bi, self.in_codes, self.in_w8, in_ws, self.had_t_in)
            qg = qkv[:, :8192].view(t, 16, 2, 256)
            q, gate = qg[:, :, 0, :], qg[:, :, 1, :]
            k = qkv[:, 8192:8704].view(t, 2, 256)
            v = qkv[:, 8704:9216].view(t, 2, 256)

            qw = self.q_norm_init + self.q_norm_delta
            qw_ste = qw + (qw.to(torch.bfloat16).float() - qw).detach()
            kw = self.k_norm_init + self.k_norm_delta
            kw_ste = kw + (kw.to(torch.bfloat16).float() - kw).detach()
            q = rms_norm_zero_centered(q, qw_ste, self.eps)
            k = rms_norm_zero_centered(k, kw_ste, self.eps)
            q = apply_partial_rope_neox(q, cos[:t], sin[:t])
            k = apply_partial_rope_neox(k, cos[:t], sin[:t])

            qh = q.transpose(0, 1).unsqueeze(0)
            kh = k.repeat_interleave(8, dim=1).transpose(0, 1).unsqueeze(0)
            vh = v.repeat_interleave(8, dim=1).transpose(0, 1).unsqueeze(0)
            core = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).squeeze(0).transpose(0, 1)
            gated = (core.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).reshape(t, 4096)
            blk = qlinear_tp2_ste(gated, self.out_codes, self.out_w8, out_ws, self.had_t_o)

        x = hc_combine(x, blk, inj)

        # 2. MLP HC + MoE
        bi_m, inj_m = self._hc(x, "mlp_hyper_connection")
        router_logits = (bi_m @ self.router_w.T).float()
        probs = F.softmax(router_logits, dim=-1)
        top_w, top_ids = torch.topk(probs, k=8, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)

        bi_q, bi_s = quantize_act_ste(bi_m, self.moe_had_t_gu)
        e_gu_ws = self.e_gu_ws_init * torch.exp(self.e_gu_ws_logd.clamp(-0.5, 0.5))
        e_dn_ws = self.e_dn_ws_init * torch.exp(self.e_dn_ws_logd.clamp(-0.5, 0.5))

        out = torch.zeros(t, 2048, dtype=torch.float32, device=bi_m.device)
        flat_ids = top_ids.reshape(-1)
        flat_w = top_w.reshape(-1)
        flat_tok = torch.arange(t, device=bi_m.device).repeat_interleave(8)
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
            gu_w = unpack_i4_bf16(self.e_gu_codes[e])
            gu = (torch.matmul(bi_q[toks], gu_w.T).float() * bi_s[toks]) * e_gu_ws[e]
            gu_bf = gu.to(torch.bfloat16).float()
            act = (F.silu(gu_bf[:, :512]) * gu_bf[:, 512:]).to(torch.bfloat16)
            y_e = qlinear_ste(act, self.e_dn_codes[e], False, e_dn_ws[e], self.e_dn_tdn[e]).float() * wts.unsqueeze(-1)
            out = out.index_add(0, toks, y_e)

        sg = torch.sigmoid((bi_m @ self.shared_gate_w.T).float())
        s_gu_ws = self.s_gu_ws_init * torch.exp(self.s_gu_ws_logd.clamp(-0.5, 0.5))
        s_dn_ws = self.s_dn_ws_init * torch.exp(self.s_dn_ws_logd.clamp(-0.5, 0.5))
        s_gu_w = unpack_i4_bf16(self.s_gu_codes)
        s_gu = (torch.matmul(bi_q, s_gu_w.T).float() * bi_s) * s_gu_ws
        s_gu_bf = s_gu.to(torch.bfloat16).float()
        s_act = (F.silu(s_gu_bf[:, :512]) * s_gu_bf[:, 512:]).to(torch.bfloat16)
        s_out = qlinear_ste(s_act, self.s_dn_codes, False, s_dn_ws, self.s_dn_tdn).float()
        blk_moe = (out + sg * s_out).to(torch.bfloat16)
        return hc_combine(x, blk_moe, inj_m)


# --------------------------------------------------------------------------- Full 2-GPU model

class Qwen4DualGpuRefiner(nn.Module):
    def __init__(
        self,
        checkpoint: Path,
        calib_dir: Path,
        dev0: torch.device,
        dev1: torch.device,
        split_layer: int = 20,
    ):
        super().__init__()
        self.dev0 = dev0
        self.dev1 = dev1
        self.split_layer = split_layer

        shards = CheckpointShards(checkpoint)
        layer_types = shards.tc["layer_types"]
        self.n_layers = len(layer_types)
        self.eps = float(shards.tc.get("rms_norm_eps", 1e-6))

        t0 = time.perf_counter()
        self.layers = nn.ModuleList()
        for l, ltype in enumerate(layer_types):
            dev = dev0 if l < split_layer else dev1
            w = shards.load_layer(l, dev)
            st = load_file(str(calib_dir / f"layer_{l:02d}.safetensors"), device=str(dev))
            mod = Qwen4RefinableLayer(l, ltype, w, st, self.eps).to(dev)
            self.layers.append(mod)
            del w, st
            if (l + 1) % 10 == 0:
                torch.cuda.empty_cache()
                with torch.cuda.device(dev1):
                    torch.cuda.empty_cache()
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
                print(
                    f"  loaded {l + 1}/{self.n_layers} layers ({time.perf_counter() - t0:.1f}s, "
                    f"vram0={torch.cuda.memory_allocated(dev0)/(1<<30):.2f}GiB, "
                    f"vram1={torch.cuda.memory_allocated(dev1)/(1<<30):.2f}GiB, rss={rss:.2f}GiB)",
                    flush=True,
                )

        # Final HC + BF16 lm_head on dev1
        self.final_hc_norm_init = shards.get("model.language_model.hyper_connection_mixer.hc_norm.weight", dev1).float()
        self.final_hc_norm_delta = nn.Parameter(torch.zeros_like(self.final_hc_norm_init))
        self.final_hc_wdn = shards.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev1)
        self.final_hc_wup = shards.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev1)
        self.lm_head = shards.get("lm_head.weight", dev1)
        shards.close()
        gc.collect()
        print(
            f"Loaded all 40 layers + lm_head in {time.perf_counter() - t0:.1f}s: "
            f"GPU0={torch.cuda.memory_allocated(dev0)/(1<<30):.2f}GiB, "
            f"GPU1={torch.cuda.memory_allocated(dev1)/(1<<30):.2f}GiB",
            flush=True,
        )

    def param_groups(self, lr_scale: float, lr_norm: float, weight_decay: float):
        scales = []
        norms = [self.final_hc_norm_delta]
        for mod in self.layers:
            scales.extend(mod.scale_params())
            norms.extend(mod.norm_gdn_params())
        return [
            {"params": scales, "lr": lr_scale, "weight_decay": weight_decay},
            {"params": norms, "lr": lr_norm, "weight_decay": weight_decay},
        ]

    def forward_hidden(
        self,
        emb_cpu: torch.Tensor,
        ple_cpu: torch.Tensor,
        cos0: torch.Tensor,
        sin0: torch.Tensor,
        cos1: torch.Tensor,
        sin1: torch.Tensor,
        *,
        use_ckpt: bool,
    ) -> torch.Tensor:
        x = emb_cpu.to(self.dev0).unsqueeze(1).expand(-1, 4, -1).contiguous()
        ple0 = ple_cpu.to(self.dev0)
        if use_ckpt:
            x = x.detach().requires_grad_(True)
        for l in range(self.split_layer):
            mod = self.layers[l]
            pe = ple0 if l == 1 else None
            if use_ckpt:
                x = checkpoint(mod, x, cos0, sin0, pe, use_reentrant=False)
            else:
                x = mod(x, cos0, sin0, pe)
        x = x.to(self.dev1)
        for l in range(self.split_layer, self.n_layers):
            mod = self.layers[l]
            if use_ckpt:
                x = checkpoint(mod, x, cos1, sin1, None, use_reentrant=False)
            else:
                x = mod(x, cos1, sin1, None)

        nw = self.final_hc_norm_init + self.final_hc_norm_delta
        nw_ste = nw + (nw.to(torch.bfloat16).float() - nw).detach()
        h, _ = hc_mix(x, nw_ste.to(torch.bfloat16), self.final_hc_wdn, self.final_hc_wup, None, eps=self.eps)
        return h

    def export_dir(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for l, mod in enumerate(self.layers):
            path = out_dir / f"layer_{l:02d}.safetensors"
            tmp = path.with_suffix(".tmp")
            save_file(mod.export_overrides(), str(tmp), metadata={"format": "qwen4_nari_override/1", "layer": str(l)})
            os.replace(tmp, path)
        g_path = out_dir / "globals.safetensors"
        tmp = g_path.with_suffix(".tmp")
        save_file(
            {
                "model.language_model.hyper_connection_mixer.hc_norm.weight": (
                    (self.final_hc_norm_init + self.final_hc_norm_delta).detach().to(torch.bfloat16).cpu().contiguous()
                )
            },
            str(tmp),
            metadata={"format": "qwen4_nari_override/1"},
        )
        os.replace(tmp, g_path)


def masked_kl_backward_chunked(
    h_dev1: torch.Tensor,
    lm_head: torch.Tensor,
    pos: torch.Tensor,
    ref_ids: torch.Tensor,
    ref_logp: torch.Tensor,
    weight: float,
    chunk: int = 128,
) -> float:
    """Memory-safe exact top-K + residual tail KL forward + backward (<0.4 GiB peak VRAM).

    Computes exact `dL/dh` chunk-by-chunk on a detached leaf, then propagates `h_dev1.backward(grad)`
    through the 40-layer trunk in one clean pass. Returns unweighted mean KL across `pos`.
    """
    n = int(pos.numel())
    h_leaf = h_dev1.detach().requires_grad_(True)
    kl_sum = 0.0
    scale = weight / max(n, 1)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        idx = pos[start:end].to(h_dev1.device, dtype=torch.long)
        r_ids = ref_ids[start:end].to(h_dev1.device, dtype=torch.long)
        r_lp = ref_logp[start:end].to(h_dev1.device, dtype=torch.float32)

        logits = (h_leaf[idx] @ lm_head.T).float()
        logp_q = F.log_softmax(logits, dim=-1)
        q_lp = logp_q.gather(dim=-1, index=r_ids)

        p_k = r_lp.exp()
        p_rest = (1.0 - p_k.sum(dim=-1)).clamp_min(1e-7)
        q_rest = (1.0 - q_lp.exp().sum(dim=-1)).clamp_min(1e-7)
        kl = (p_k * (r_lp - q_lp)).sum(dim=-1) + p_rest * (p_rest.log() - q_rest.log())
        (kl.sum() * scale).backward()
        kl_sum += float(kl.detach().sum().item())
    h_dev1.backward(h_leaf.grad)
    return kl_sum / max(n, 1)


@torch.no_grad()
def evaluate_val(
    model: Qwen4DualGpuRefiner,
    val_embs: list[torch.Tensor],
    val_ples: list[torch.Tensor],
    val_refs: list[dict],
    cos0: torch.Tensor,
    sin0: torch.Tensor,
    cos1: torch.Tensor,
    sin1: torch.Tensor,
) -> dict:
    model.eval()
    per_seq = []
    for emb, ple, ref in zip(val_embs, val_ples, val_refs):
        h = model.forward_hidden(emb, ple, cos0, sin0, cos1, sin1, use_ckpt=False)
        pos = ref["pos"].long()
        tgt = ref["tgt"].long()
        ref_ids = ref["top_ids"]
        ref_logp = ref["top_logp"]
        n = int(pos.numel())
        kl5_r_sum = 0.0
        kl5_f_sum = 0.0
        top1_sum = 0.0
        nll_sum = 0.0
        for start in range(0, n, 128):
            end = min(start + 128, n)
            idx = pos[start:end].to(model.dev1)
            t_ch = tgt[start:end].to(model.dev1)
            logits = (h[idx] @ model.lm_head.T).float()
            logp = F.log_softmax(logits, dim=-1)
            nll_sum += float(-logp.gather(-1, t_ch.unsqueeze(-1)).sum().item())

            r_ids = ref_ids[start:end, :5].to(model.dev1, dtype=torch.long)
            r_lp = ref_logp[start:end, :5].to(model.dev1, dtype=torch.float32)
            q_lp = logp.gather(-1, r_ids)

            p_r = F.softmax(r_lp, dim=-1)
            kl_r = (p_r * (F.log_softmax(r_lp, dim=-1) - F.log_softmax(q_lp, dim=-1))).sum(dim=-1)
            kl_f = (r_lp.exp() * (r_lp - q_lp)).sum(dim=-1)
            t1 = (logits.argmax(dim=-1) == r_ids[:, 0]).float()

            kl5_r_sum += float(kl_r.sum().item())
            kl5_f_sum += float(kl_f.sum().item())
            top1_sum += float(t1.sum().item())
        per_seq.append(
            {
                "domain": ref["domain"],
                "count": n,
                "kl_top5_renorm": kl5_r_sum / max(n, 1),
                "kl_top5_full": kl5_f_sum / max(n, 1),
                "top1_match": top1_sum / max(n, 1),
                "nll_q": nll_sum / max(n, 1),
                "nll_bf16": ref["nll_mean"],
            }
        )

    summary = {}
    for group in ("jaynet_agent", "general", "all"):
        sub = (
            per_seq
            if group == "all"
            else [r for r in per_seq if r["domain"].startswith("jaynet_agent") == (group == "jaynet_agent")]
        )
        tot = sum(r["count"] for r in sub)
        wavg = lambda k: sum(r[k] * r["count"] for r in sub) / max(tot, 1)
        summary[group] = {
            "tokens": tot,
            "kl_top5_renorm": round(wavg("kl_top5_renorm"), 5),
            "kl_top5_full": round(wavg("kl_top5_full"), 5),
            "top1_match": round(wavg("top1_match"), 4),
            "nll_q": round(wavg("nll_q"), 4),
            "nll_bf16": round(wavg("nll_bf16"), 4),
            "delta_nll": round(wavg("nll_q") - wavg("nll_bf16"), 4),
        }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=Path("/srv/models/Qwen/Qwen4-35B-A3B"))
    ap.add_argument(
        "--ple-dir",
        type=Path,
        default=Path("/srv/models/saber-models/saber-packs/qwen4-35b-a3b-mxfp4-w4a8/ple"),
    )
    ap.add_argument("--calib-dir", type=Path, required=True)
    ap.add_argument("--train-dataset", type=Path, required=True)
    ap.add_argument("--train-teacher", type=Path, required=True)
    ap.add_argument("--val-dataset", type=Path, required=True)
    ap.add_argument("--val-ref", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-scale", type=float, default=2e-4)
    ap.add_argument("--lr-norm", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--agent-weight", type=float, default=1.5)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--max-seqs", type=int, default=0, help="If >0, train on first N shuffled seqs per epoch (for fast LR pilot)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")

    train_seqs = torch.load(args.train_dataset, map_location="cpu", weights_only=False)["sequences"]
    train_refs = torch.load(args.train_teacher, map_location="cpu", weights_only=False)["refs"]
    val_seqs = torch.load(args.val_dataset, map_location="cpu", weights_only=False)["sequences"]
    val_refs = torch.load(args.val_ref, map_location="cpu", weights_only=False)["refs"]
    assert len(train_seqs) == len(train_refs) and len(val_seqs) == len(val_refs)

    # Pre-gather embeddings + PLE once on CPU, then free embed_tokens
    shards = CheckpointShards(args.checkpoint)
    emb_w = shards.get("model.language_model.embed_tokens.weight", "cpu")
    train_embs = [emb_w[s["input_ids"]].contiguous() for s in train_seqs]
    val_embs = [emb_w[s["input_ids"]].contiguous() for s in val_seqs]
    del emb_w

    ple_cache = args.train_dataset.with_suffix(".ple_cache.pt")
    if ple_cache.is_file():
        train_ples = torch.load(ple_cache, map_location="cpu", weights_only=False)
    else:
        pt = PleTable(shards, args.ple_dir, layer=1)
        train_ples = [pt.gather(s["input_ids"]) for s in train_seqs]
        pt.close()
        torch.save(train_ples, ple_cache)

    val_ple_cache = args.val_dataset.with_suffix(".ple_cache.pt")
    if val_ple_cache.is_file():
        val_ples = torch.load(val_ple_cache, map_location="cpu", weights_only=False)
    else:
        pt = PleTable(shards, args.ple_dir, layer=1)
        val_ples = [pt.gather(s["input_ids"]) for s in val_seqs]
        pt.close()
        torch.save(val_ples, val_ple_cache)
    shards.close()
    gc.collect()

    max_len = max(
        max(int(e.shape[0]) for e in train_embs),
        max(int(e.shape[0]) for e in val_embs),
    )
    cos0, sin0 = build_rope_cache(max_len + 16, dev0)
    cos1, sin1 = build_rope_cache(max_len + 16, dev1)

    print("Loading 40-layer Qwen4 MACaQ model across cuda:0 + cuda:1...", flush=True)
    model = Qwen4DualGpuRefiner(args.checkpoint, args.calib_dir, dev0, dev1, split_layer=20)

    # Baseline check before step 0
    t_v = time.perf_counter()
    base_val = evaluate_val(model, val_embs, val_ples, val_refs, cos0, sin0, cos1, sin1)
    print(f"[Epoch 0 baseline] ({time.perf_counter() - t_v:.1f}s): {json.dumps(base_val)}", flush=True)
    best_score = base_val["all"]["kl_top5_renorm"]
    history = [{"epoch": 0, "val": base_val}]

    optimizer = torch.optim.AdamW(model.param_groups(args.lr_scale, args.lr_norm, args.weight_decay))
    n_train = min(len(train_seqs), args.max_seqs) if args.max_seqs > 0 else len(train_seqs)
    steps_per_epoch = math.ceil(n_train / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(2, int(0.1 * total_steps))

    def lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_mult)
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_seqs)))
        random.shuffle(order)
        order = order[:n_train]
        optimizer.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        ep_start = time.perf_counter()

        for idx_pos, seq_i in enumerate(order):
            ref = train_refs[seq_i]
            h = model.forward_hidden(
                train_embs[seq_i], train_ples[seq_i], cos0, sin0, cos1, sin1, use_ckpt=True
            )
            w_dom = args.agent_weight if ref["domain"].startswith("jaynet_agent") else 1.0
            kl_mean = masked_kl_backward_chunked(
                h, model.lm_head, ref["pos"], ref["top_ids"], ref["top_logp"],
                weight=w_dom / args.grad_accum, chunk=128,
            )
            ep_loss_sum += kl_mean

            is_step = ((idx_pos + 1) % args.grad_accum == 0) or (idx_pos + 1 == len(order))
            if is_step:
                gnorm = float(torch.nn.utils.clip_grad_norm_(
                    [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None],
                    args.grad_clip,
                ).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if (global_step <= 4) or (idx_pos + 1) % 16 == 0 or (idx_pos + 1) == len(order):
                    print(
                        f"  ep {epoch}/{args.epochs} step {global_step:3d} seq {idx_pos + 1:2d}/{len(order)} "
                        f"kl64={kl_mean:.5f} avg={ep_loss_sum / (idx_pos + 1):.5f} "
                        f"gnorm={gnorm:.3f} lr={scheduler.get_last_lr()[0]:.2e} t={time.perf_counter() - ep_start:.1f}s",
                        flush=True,
                    )

        t_v = time.perf_counter()
        val_res = evaluate_val(model, val_embs, val_ples, val_refs, cos0, sin0, cos1, sin1)
        score = val_res["all"]["kl_top5_renorm"]
        improved = score < best_score
        if improved:
            best_score = score
            model.export_dir(args.out_dir)
        history.append(
            {
                "epoch": epoch,
                "train_kl64": round(ep_loss_sum / len(order), 5),
                "val": val_res,
                "saved_best": improved,
                "epoch_s": round(time.perf_counter() - ep_start, 1),
            }
        )
        print(
            f"[Epoch {epoch} val] ({time.perf_counter() - t_v:.1f}s, saved={improved}): "
            f"agent_kl5={val_res['jaynet_agent']['kl_top5_renorm']:.5f} "
            f"(top1={val_res['jaynet_agent']['top1_match']:.4f}), "
            f"gen_kl5={val_res['general']['kl_top5_renorm']:.5f} "
            f"(top1={val_res['general']['top1_match']:.4f}), "
            f"all_kl5={score:.5f}",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "nari_refine_log.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Phase-4 refinement complete. Best combined Top-5 KL = {best_score:.5f} -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
