#!/usr/bin/env python3
"""Exact layer-by-layer PyTorch BF16 forward reference for Qwen4-35B-A3B (`qwen4_moe`).

Matches Saber's HIP kernels op-for-op (4-stream Hyper-Connections, Layer-1 PLE n-gram lookup +
dilated conv, 30x GDN with sigmoid-gated RMSNorm and chunkwise gated delta rule, 10x dense QSA
with GQA8 + partial neox RoPE + sigmoid gate, 256-expert top-8 MoE + shared expert, final HC +
BF16 lm_head). Designed to stream one layer at a time on a single 32 GB R9700 GPU for:
  1. Phase 2: MACaQ W4A8-iu8 masked-Hessian calibration (`qwen4_macaq_calibrate.py`)
  2. Phase 2 Gate: exact BF16 reference logits for top-5 KL comparison
  3. Phase 4: JayNet-NARI masked-KL refinement
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


# --------------------------------------------------------------------------- Checkpoint loader

class CheckpointShards:
    """Memory-safe safetensors shard reader: opens each shard strictly per-call and advises
    the OS (`POSIX_FADV_DONTNEED`) to drop page cache so 106 GB checkpoints never pressure RAM."""

    def __init__(self, checkpoint: Path):
        self.root = checkpoint
        self.config = json.loads((checkpoint / "config.json").read_text())
        self.tc = self.config.get("text_config", self.config)
        idx = json.loads((checkpoint / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]

    @staticmethod
    def _drop_cache(path: Path) -> None:
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass

    def close(self) -> None:
        pass

    def get(self, name: str, device: torch.device | str = "cpu") -> torch.Tensor:
        p = self.root / self.weight_map[name]
        with safe_open(str(p), framework="pt", device="cpu") as h:
            t = h.get_tensor(name).to(device=device)
        self._drop_cache(p)
        return t

    def load_layer(self, layer: int, device: torch.device | str) -> dict[str, torch.Tensor]:
        prefix = f"model.language_model.layers.{layer}."
        out: dict[str, torch.Tensor] = {}
        by_shard: dict[str, list[str]] = {}
        for k, fname in self.weight_map.items():
            if not k.startswith(prefix):
                continue
            # Skip raw 128 PLE embedding table shards (we read ple_table.bin via seek/mmap)
            if ".ngram_embedding." in k:
                continue
            by_shard.setdefault(fname, []).append(k)
        for fname, keys in by_shard.items():
            p = self.root / fname
            with safe_open(str(p), framework="pt", device="cpu") as h:
                for k in keys:
                    out[k[len(prefix) :]] = h.get_tensor(k).to(device=device)
            self._drop_cache(p)
        return out


# --------------------------------------------------------------------------- PLE hash & mmap table

class PleTable:
    """Host-side PLE n-gram hash + mmap gather over `ple_table.bin` matching Saber's `PleHash`."""

    def __init__(self, shards: CheckpointShards, ple_dir: Path, layer: int = 1):
        p = f"model.language_model.layers.{layer}.ple_embedding"
        # Check exact buffer names in weight_map
        mult_k = self._find(shards, f"layers.{layer}.", "layer_multipliers")
        size_k = self._find(shards, f"layers.{layer}.", "ngram_heads_vocab_sizes")
        off_k = self._find(shards, f"layers.{layer}.", "ngram_heads_offsets")
        self.multipliers = shards.get(mult_k).to(torch.int64).tolist()
        self.sizes = shards.get(size_k).to(torch.int64).tolist()
        self.offsets = shards.get(off_k).to(torch.int64).tolist()
        self.heads_per_ngram = len(self.sizes) // (len(self.multipliers) - 1)
        self.eos = int(shards.tc.get("eos_token_id", 248044))
        idx = json.loads((ple_dir / "ple_index.json").read_text())
        self.rows = int(idx["table"]["rows"])
        self.row_dim = int(idx["table"]["row_dim"])
        self.rows_per_token = int(idx["table"]["rows_per_token"])
        self.table_path = ple_dir / "ple_table.bin"
        self.row_bytes = self.row_dim * 2  # 256 bytes/row

    def close(self) -> None:
        CheckpointShards._drop_cache(self.table_path)

    @staticmethod
    def _find(shards: CheckpointShards, sub1: str, sub2: str) -> str:
        for k in shards.weight_map:
            if sub1 in k and k.endswith(sub2):
                return k
        raise KeyError(f"PLE hash buffer matching {sub1}*{sub2} not found in checkpoint")

    def gather(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return `[T, 2048]` BF16 tensor on CPU for a 1D `tokens` LongTensor."""
        toks = tokens.tolist()
        eos = self.eos
        m0, m1, m2 = self.multipliers[0], self.multipliers[1], self.multipliers[2]
        hpn = self.heads_per_ngram
        sizes = self.sizes
        offsets = self.offsets
        mask64 = (1 << 64) - 1
        sign64 = 1 << 63

        def i64_mul(a: int, b: int) -> int:
            v = (a * b) & mask64
            return v - (1 << 64) if (v & sign64) else v

        def i64_rem_euclid(v: int, mod: int) -> int:
            r = v % mod
            return r if r >= 0 else r + mod

        row_ids = np.empty((len(toks), len(sizes)), dtype=np.int64)
        prev0, prev1 = eos, eos
        for i, t in enumerate(toks):
            ok1 = prev1 != eos
            ok2 = ok1 and (prev0 != eos)
            s0 = int(t)
            s1 = prev1 if ok1 else eos
            s2 = prev0 if ok2 else eos
            mix2 = i64_mul(s0, m0) ^ i64_mul(s1, m1)
            mix3 = mix2 ^ i64_mul(s2, m2)
            for h in range(hpn):
                row_ids[i, h] = i64_rem_euclid(mix2, sizes[h]) + offsets[h]
            for h in range(hpn, 2 * hpn):
                row_ids[i, h] = i64_rem_euclid(mix3, sizes[h]) + offsets[h]
            prev0, prev1 = prev1, s0

        # Use pread directly (zero 41 GB mmap!) for tiny RAM footprint
        flat_ids = row_ids.reshape(-1)
        buf = bytearray(len(flat_ids) * self.row_bytes)
        fd = os.open(str(self.table_path), os.O_RDONLY)
        try:
            rb = self.row_bytes
            for idx_i, rid in enumerate(flat_ids.tolist()):
                buf[idx_i * rb : (idx_i + 1) * rb] = os.pread(fd, rb, rid * rb)
        finally:
            os.close(fd)
        arr = np.frombuffer(buf, dtype=np.uint16).reshape(len(toks), -1).copy()
        return torch.from_numpy(arr).view(torch.bfloat16)


# --------------------------------------------------------------------------- Core Qwen4 ops

def rms_norm_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return ((xf * inv) * (1.0 + w.float())).to(x.dtype)


def rms_norm_plain(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return ((xf * inv) * w.float()).to(x.dtype)


def hc_mix(
    x: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inj: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """4-stream Hyper-Connection mix matching `qwen4_hc.hip`.

    `x`: `[T, 4, 2048]` BF16. Returns `(bi [T, 2048] BF16, inj [T, 4] BF16 | None)`.
    """
    t = x.shape[0]
    nw = hc_norm_w.view(4, 2048)
    xn = rms_norm_zero_centered(x, nw, eps=eps).reshape(t, 8192)
    lora = F.silu((xn @ w_down.T).float() * 0.25).to(torch.bfloat16)
    inj = (xn @ w_inj.T) if w_inj is not None else None
    g = (lora @ w_up.T).view(t, 4, 2048)
    bi = (torch.sigmoid(g.float()) * xn.view(t, 4, 2048).float()).sum(dim=1) * 0.25
    return bi.to(torch.bfloat16), inj


def hc_combine(x: torch.Tensor, blk: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
    """`x [T, 4, 2048]` + `blk [T, 2048]` * `2 * sigmoid(inj [T, 4] * 0.25)`."""
    gain = 2.0 * torch.sigmoid(inj.float() * 0.25)  # [T, 4]
    out = x.float() + blk.float().unsqueeze(1) * gain.unsqueeze(-1)
    return out.to(torch.bfloat16)


def ple_forward(
    x: torch.Tensor,
    ple_emb: torch.Tensor,
    w: dict[str, torch.Tensor],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Layer-1 PLE block matching `qwen4_ple.hip`."""
    t = x.shape[0]
    key = (ple_emb @ w["ple.key_proj.weight"].T).view(t, 4, 2048)
    val = ple_emb @ w["ple.value_proj.weight"].T  # [T, 2048]

    kn = rms_norm_zero_centered(key, w["ple.norm_key.weight"].view(4, 2048), eps)
    qn = rms_norm_zero_centered(x, w["ple.norm_query.weight"].view(4, 2048), eps)
    d = (kn.float() * qn.float()).sum(dim=-1) / math.sqrt(2048.0)  # [T, 4]
    mag = torch.sqrt(d.abs().clamp_min(1e-6))
    gate = torch.sigmoid(torch.sign(d) * mag).to(torch.bfloat16)  # [T, 4]

    gv = (gate.unsqueeze(-1).float() * val.unsqueeze(1).float()).to(torch.bfloat16)  # [T, 4, 2048]
    xc = rms_norm_zero_centered(gv, w["ple.norm_conv.weight"].view(4, 2048), eps).reshape(t, 8192)

    # Causal dilated depthwise conv1d: kernel=4, dilation=3 -> left pad = 3 * 3 = 9
    cw = w["ple.conv1d.weight"].float()  # [8192, 1, 4]
    xc_t = F.pad(xc.float().T.unsqueeze(0), (9, 0))  # [1, 8192, T+9]
    conv_out = F.conv1d(xc_t, cw, dilation=3, groups=8192).squeeze(0).T.to(torch.bfloat16)  # [T, 8192]
    p = (gv.reshape(t, 8192).float() + F.silu(conv_out.float())).to(torch.bfloat16)
    return (x.reshape(t, 8192).float() + p.float()).to(torch.bfloat16).view(t, 4, 2048)


# --------------------------------------------------------------------------- GDN (chunkwise parallel delta rule)

def invert_unit_lower(L: torch.Tensor) -> torch.Tensor:
    """Exact inverse of unit lower-triangular `[..., C, C]` (C power of 2, e.g. 64) via block
    doubling. Uses only batched GEMMs (avoids ROCm `hipblasStrsmBatched` workspace failures)."""
    c = L.shape[-1]
    inv = torch.eye(c, dtype=L.dtype, device=L.device).expand_as(L).clone()
    idx = torch.arange(0, c, 2, device=L.device)
    inv[..., idx + 1, idx] = -L[..., idx + 1, idx]
    blk = 2
    while blk < c:
        nb = c // (2 * blk)
        a_inv = torch.stack(
            [inv[..., 2 * i * blk : (2 * i + 1) * blk, 2 * i * blk : (2 * i + 1) * blk] for i in range(nb)],
            dim=-3,
        )
        b_inv = torch.stack(
            [inv[..., (2 * i + 1) * blk : (2 * i + 2) * blk, (2 * i + 1) * blk : (2 * i + 2) * blk] for i in range(nb)],
            dim=-3,
        )
        c_blk = torch.stack(
            [L[..., (2 * i + 1) * blk : (2 * i + 2) * blk, 2 * i * blk : (2 * i + 1) * blk] for i in range(nb)],
            dim=-3,
        )
        lower = -torch.matmul(torch.matmul(b_inv, c_blk), a_inv)
        for i in range(nb):
            inv[..., (2 * i + 1) * blk : (2 * i + 2) * blk, 2 * i * blk : (2 * i + 1) * blk] = lower[..., i, :, :]
        blk *= 2
    return inv


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact chunkwise parallel gated delta rule (FLA / Qwen3.5 / Qwen4) in FP32 on GPU.

    Shapes:
      q, k, v: `[H, T, D]` (`H=32, D=128`)
      g, beta: `[H, T]` (g <= 0 log-decay, beta in (0, 1))
    Returns `[H, T, D]` FP32.
    """
    h, t, d = q.shape
    c = chunk_size
    pad = (c - (t % c)) % c
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))
    nc = q.shape[1] // c

    q = q.view(h, nc, c, d)
    k = k.view(h, nc, c, d)
    v = v.view(h, nc, c, d)
    g = g.view(h, nc, c)
    beta = beta.view(h, nc, c)

    # Cumulative log-decay within each chunk
    g_cum = g.cumsum(dim=-1)  # [H, nc, C]
    # Pairwise decay mask L[i, j] = exp(g_cum[i] - g_cum[j]) for i >= j, 0 for i < j
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [H, nc, C, C]
    tril_strict = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1)
    tril_incl = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)

    decay_strict = torch.where(tril_strict, torch.exp(g_diff.clamp(-40.0, 40.0)), torch.zeros_like(g_diff))
    decay_incl = torch.where(tril_incl, torch.exp(g_diff.clamp(-40.0, 40.0)), torch.zeros_like(g_diff))

    k_beta = k * beta.unsqueeze(-1)  # [H, nc, C, D]
    v_beta = v * beta.unsqueeze(-1)

    # WY solve: (I + strict_tril(k_beta @ k^T * decay)) * A = I -> A = invert_unit_lower(L_mat)
    kk = torch.matmul(k_beta, k.transpose(-1, -2)) * decay_strict  # [H, nc, C, C]
    eye = torch.eye(c, device=q.device, dtype=torch.float32)
    L_mat = eye + kk
    L_inv = invert_unit_lower(L_mat)
    k_beta_g = k_beta * torch.exp(g_cum).unsqueeze(-1)
    rhs = torch.cat([v_beta, k_beta_g], dim=-1)  # [H, nc, C, 2D]
    sol = torch.matmul(L_inv, rhs)
    u_all, w_all = sol[..., :d], sol[..., d:]  # [H, nc, C, D]

    # Precompute intra-chunk attention matrix Q @ K^T * decay_incl
    attn_intra = torch.matmul(q, k.transpose(-1, -2)) * decay_incl  # [H, nc, C, C]
    q_exp_g = q * torch.exp(g_cum).unsqueeze(-1)  # [H, nc, C, D]
    k_decay_end = k * torch.exp((g_cum[..., -1:] - g_cum).clamp(-40.0, 40.0)).unsqueeze(-1)
    chunk_decay = torch.exp(g_cum[..., -1]).unsqueeze(-1).unsqueeze(-1)  # [H, nc, 1, 1]

    state = torch.zeros(h, d, d, device=q.device, dtype=torch.float32)
    outs = torch.empty(h, nc, c, d, device=q.device, dtype=torch.float32)
    for i in range(nc):
        u_i = u_all[:, i] - torch.matmul(w_all[:, i], state)  # [H, C, D]
        o_inter = torch.matmul(q_exp_g[:, i], state)
        o_intra = torch.matmul(attn_intra[:, i], u_i)
        outs[:, i] = o_inter + o_intra
        state = state * chunk_decay[:, i] + torch.matmul(k_decay_end[:, i].transpose(-1, -2), u_i)

    return outs.reshape(h, nc * c, d)[:, :t, :]


def gdn_forward(
    bi: torch.Tensor,
    w: dict[str, torch.Tensor],
    *,
    lin_qkvz: Callable[[torch.Tensor], torch.Tensor] | None = None,
    lin_out: Callable[[torch.Tensor], torch.Tensor] | None = None,
    capture_out_in: Callable[[torch.Tensor], None] | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact GDN block (`linear_attention`, 16 K heads / 32 V heads, dim=128, sigmoid norm gate)."""
    t = bi.shape[0]
    if lin_qkvz is not None:
        qkvz = lin_qkvz(bi)
        qkv = qkvz[:, :8192]
        z = qkvz[:, 8192:]
    else:
        qkv = bi @ w["linear_attn.in_proj_qkv.weight"].T
        z = bi @ w["linear_attn.in_proj_z.weight"].T

    a = (bi @ w["linear_attn.in_proj_a.weight"].T).float()  # [T, 32]
    b = (bi @ w["linear_attn.in_proj_b.weight"].T).float()  # [T, 32]

    # Causal depthwise conv1d (kernel=4, left-pad=3) + SiLU
    cw = w["linear_attn.conv1d.weight"].float()  # [8192, 1, 4]
    qkv_t = F.pad(qkv.float().T.unsqueeze(0), (3, 0))
    conv = F.silu(F.conv1d(qkv_t, cw, groups=8192).squeeze(0).T)  # [T, 8192] FP32

    q = conv[:, :2048].view(t, 16, 128)
    k = conv[:, 2048:4096].view(t, 16, 128)
    v = conv[:, 4096:8192].view(t, 32, 128)

    # L2 normalize q, k (eps=1e-6), scale q by 1/sqrt(128), repeat_interleave to 32 heads
    q = (q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + eps)) * (1.0 / math.sqrt(128.0))
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + eps)
    q = q.repeat_interleave(2, dim=1).transpose(0, 1).contiguous()  # [32, T, 128]
    k = k.repeat_interleave(2, dim=1).transpose(0, 1).contiguous()
    v = v.transpose(0, 1).contiguous()

    a_log = w["linear_attn.A_log"].float()  # [32]
    dt_bias = w["linear_attn.dt_bias"].float()  # [32]
    g = (-torch.exp(a_log) * F.softplus(a + dt_bias, threshold=20.0)).transpose(0, 1).contiguous()
    beta = torch.sigmoid(b).transpose(0, 1).contiguous()

    core = chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64)  # [32, T, 128]
    core = core.transpose(0, 1).contiguous()  # [T, 32, 128]

    # Sigmoid-gated RMSNorm (plain weight, NOT 1+w — matches qwen4_hc.hip line 526)
    norm_w = w["linear_attn.norm.weight"].float()  # [128]
    inv = torch.rsqrt(core.square().mean(dim=-1, keepdim=True) + eps)
    gated = ((core * inv) * norm_w * torch.sigmoid(z.float().view(t, 32, 128))).to(torch.bfloat16)
    gated = gated.reshape(t, 4096)

    if capture_out_in is not None:
        capture_out_in(gated)
    if lin_out is not None:
        return lin_out(gated)
    return gated @ w["linear_attn.out_proj.weight"].T


# --------------------------------------------------------------------------- QSA (dense exact <= 2050)

def apply_partial_rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply neox half-split RoPE to first 64 dims of `[T, H, 256]`."""
    rot = x[..., :64].float()
    r0, r1 = rot[..., :32], rot[..., 32:64]
    c = cos.unsqueeze(1)  # [T, 1, 32]
    s = sin.unsqueeze(1)
    y0 = r0 * c - r1 * s
    y1 = r1 * c + r0 * s
    out = torch.cat([y0.to(x.dtype), y1.to(x.dtype), x[..., 64:]], dim=-1)
    return out


def build_rope_cache(max_len: int, device: torch.device, rot_dim: int = 64, theta: float = 1e7):
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=device) / rot_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)  # [T, 32]
    return torch.cos(freqs), torch.sin(freqs)


def qsa_forward(
    bi: torch.Tensor,
    w: dict[str, torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    lin_qkv: Callable[[torch.Tensor], torch.Tensor] | None = None,
    lin_o: Callable[[torch.Tensor], torch.Tensor] | None = None,
    capture_o_in: Callable[[torch.Tensor], None] | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact dense QSA block (`full_attention`, 16 Q heads, 2 KV heads, HD=256, rot=64, sigmoid gate)."""
    t = bi.shape[0]
    if lin_qkv is not None:
        qkv = lin_qkv(bi)
        qg = qkv[:, :8192].view(t, 16, 2, 256)
        k = qkv[:, 8192:8704].view(t, 2, 256)
        v = qkv[:, 8704:9216].view(t, 2, 256)
    else:
        qg = (bi @ w["self_attn.q_proj.weight"].T).view(t, 16, 2, 256)
        k = (bi @ w["self_attn.k_proj.weight"].T).view(t, 2, 256)
        v = (bi @ w["self_attn.v_proj.weight"].T).view(t, 2, 256)

    q = qg[:, :, 0, :]
    gate = qg[:, :, 1, :]

    q = rms_norm_zero_centered(q, w["self_attn.q_norm.weight"], eps)
    k = rms_norm_zero_centered(k, w["self_attn.k_norm.weight"], eps)
    q = apply_partial_rope_neox(q, cos[:t], sin[:t])
    k = apply_partial_rope_neox(k, cos[:t], sin[:t])

    # SDPA expects [B, H, T, D]
    qh = q.transpose(0, 1).unsqueeze(0)  # [1, 16, T, 256]
    kh = k.repeat_interleave(8, dim=1).transpose(0, 1).unsqueeze(0)
    vh = v.repeat_interleave(8, dim=1).transpose(0, 1).unsqueeze(0)
    core = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)  # [1, 16, T, 256]
    core = core.squeeze(0).transpose(0, 1)  # [T, 16, 256]

    gated = (core.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).reshape(t, 4096)
    if capture_o_in is not None:
        capture_o_in(gated)
    if lin_o is not None:
        return lin_o(gated)
    return gated @ w["self_attn.o_proj.weight"].T


# --------------------------------------------------------------------------- MoE (256 experts, top-8 + shared)

def moe_forward_bf16(
    bi: torch.Tensor,
    w: dict[str, torch.Tensor],
    *,
    capture_expert_dn: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
    capture_shared_dn: Callable[[torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Exact BF16 MoE forward matching `occamy_moe.hip` (softmax -> topk8 -> renorm + shared gate)."""
    t = bi.shape[0]
    router_logits = (bi @ w["mlp.gate.weight"].T).float()  # [T, 256]
    probs = F.softmax(router_logits, dim=-1)
    top_w, top_ids = torch.topk(probs, k=8, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    e_gu = w["mlp.experts.gate_up_proj"]  # [256, 1024, 2048]
    e_dn = w["mlp.experts.down_proj"]  # [256, 2048, 512]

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
        x_e = bi[toks]  # [cnt, 2048]
        gu = x_e @ e_gu[e].T  # [cnt, 1024]
        act = (F.silu(gu[:, :512].float()) * gu[:, 512:].float()).to(torch.bfloat16)
        if capture_expert_dn is not None:
            capture_expert_dn(e, act, toks)
        y_e = (act @ e_dn[e].T).float() * wts.unsqueeze(-1)
        out.index_add_(0, toks, y_e)

    # Shared expert
    sg = torch.sigmoid((bi @ w["mlp.shared_expert_gate.weight"].T).float())  # [T, 1]
    s_g = bi @ w["mlp.shared_expert.gate_proj.weight"].T
    s_u = bi @ w["mlp.shared_expert.up_proj.weight"].T
    s_act = (F.silu(s_g.float()) * s_u.float()).to(torch.bfloat16)
    if capture_shared_dn is not None:
        capture_shared_dn(s_act)
    s_out = (s_act @ w["mlp.shared_expert.down_proj.weight"].T).float()
    out = out + sg * s_out
    return out.to(torch.bfloat16)


# --------------------------------------------------------------------------- Quick BF16 sanity test

@torch.no_grad()
def _selftest_prompt(checkpoint: Path, ple_dir: Path, prompt: str, device: str) -> None:
    from tokenizers import Tokenizer
    import time

    t0 = time.perf_counter()
    dev = torch.device(device)
    tok_path = checkpoint / "tokenizer-compat" / "tokenizer.json"
    if not tok_path.is_file():
        tok_path = checkpoint / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    ids = tok.encode(prompt, add_special_tokens=False).ids
    print(f"Prompt ({len(ids)} tokens): {prompt!r}", flush=True)

    shards = CheckpointShards(checkpoint)
    ple = PleTable(shards, ple_dir, layer=1)
    tokens = torch.tensor(ids, dtype=torch.long)
    emb_w = shards.get("model.language_model.embed_tokens.weight", "cpu")
    x0 = emb_w[tokens].to(dev)  # [T, 2048]
    del emb_w
    x = x0.unsqueeze(1).expand(-1, 4, -1).contiguous()  # [T, 4, 2048]
    ple_emb = ple.gather(tokens).to(dev)
    ple.close()
    cos, sin = build_rope_cache(len(ids) + 16, dev)
    layer_types = shards.tc["layer_types"]
    eps = float(shards.tc.get("rms_norm_eps", 1e-6))

    for l, ltype in enumerate(layer_types):
        w = shards.load_layer(l, dev)
        if l == 1:
            x = ple_forward(x, ple_emb, w, eps=eps)
            del ple_emb
        bi, inj = hc_mix(
            x,
            w["attn_hyper_connection.hc_norm.weight"],
            w["attn_hyper_connection.input_mix_weight_down.weight"],
            w["attn_hyper_connection.input_mix_weight_up.weight"],
            w["attn_hyper_connection.block_inject_weight.weight"],
            eps=eps,
        )
        if ltype == "linear_attention":
            blk = gdn_forward(bi, w, eps=eps)
        else:
            blk = qsa_forward(bi, w, cos, sin, eps=eps)
        x = hc_combine(x, blk, inj)

        bi, inj = hc_mix(
            x,
            w["mlp_hyper_connection.hc_norm.weight"],
            w["mlp_hyper_connection.input_mix_weight_down.weight"],
            w["mlp_hyper_connection.input_mix_weight_up.weight"],
            w["mlp_hyper_connection.block_inject_weight.weight"],
            eps=eps,
        )
        blk = moe_forward_bf16(bi, w)
        x = hc_combine(x, blk, inj)
        del w
        torch.cuda.empty_cache()
        if (l + 1) % 10 == 0:
            import resource
            rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
            print(f"  layer {l + 1}/40 done ({time.perf_counter() - t0:.1f}s, max_rss={rss_gb:.2f} GiB)", flush=True)

    final_h, _ = hc_mix(
        x,
        shards.get("model.language_model.hyper_connection_mixer.hc_norm.weight", dev),
        shards.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev),
        shards.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev),
        None,
        eps=eps,
    )
    lm_head = shards.get("lm_head.weight", dev)
    logits = (final_h[-1:] @ lm_head.T).float().squeeze(0)
    probs = F.softmax(logits, dim=-1)
    topv, topi = torch.topk(probs, 8)
    print(f"Finished 40 layers in {time.perf_counter() - t0:.1f}s. Top-8 next tokens:", flush=True)
    for p_val, tid in zip(topv.tolist(), topi.tolist()):
        print(f"  id={tid:6d} p={p_val:.4f} text={tok.decode([tid])!r}", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("/srv/models/Qwen/Qwen4-35B-A3B"))
    ap.add_argument(
        "--ple-dir",
        type=Path,
        default=Path("/srv/models/saber-models/saber-packs/qwen4-35b-a3b-mxfp4-w4a8/ple"),
    )
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    _selftest_prompt(args.checkpoint, args.ple_dir, args.prompt, args.device)
