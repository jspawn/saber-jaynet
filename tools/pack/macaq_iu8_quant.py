"""Torch numerics for Saber's MACaQ W4A8-iu8 calibration experiment.

The balance and flip-refinement algorithms follow MACaQ (Apache-2.0,
https://github.com/huawei-csl/MACaQ). The storage and activation arithmetic follow Saber's
``macaq_iu8/1`` contract: per-row signed integer codes, one f32 scale per output row, shared f32
per-input-channel transforms, and normalized block-32 Sylvester-Hadamard rotations.
"""

from __future__ import annotations

import torch
from torch import nn

HAD32_INV = float.fromhex("0x1.6a09e6p-3")


def hadamard32(x: torch.Tensor) -> torch.Tensor:
    """Apply Saber's f32 block transform on the last axis, with normalization last."""
    if x.shape[-1] % 32 or x.dtype != torch.float32:
        raise ValueError("hadamard32 needs an f32 last dimension divisible by 32")
    out = x.clone().reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    for stage in (1, 2, 4, 8, 16):
        pairs = out.reshape(*out.shape[:-1], 32 // (2 * stage), 2, stage)
        lo = pairs[..., 0, :].clone()
        hi = pairs[..., 1, :].clone()
        pairs[..., 0, :] = lo + hi
        pairs[..., 1, :] = lo - hi
    return out.reshape_as(x) * HAD32_INV


def rotate_hessian(hessian: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    scaled = hessian * transform[:, None] * transform[None, :]
    return hadamard32(hadamard32(scaled).transpose(-1, -2)).transpose(-1, -2).contiguous()


def shared_transform(weights, hessian: torch.Tensor, count: int, alpha: float) -> torch.Tensor:
    """One D1 vector for every linear sharing an activation site."""
    if not weights or not 0 <= alpha <= 1:
        raise ValueError("shared_transform needs weights and 0 <= alpha <= 1")
    total = sum(weight.shape[0] for weight in weights)
    if total < 2:
        raise ValueError("a column standard deviation needs at least two rows")
    device = hessian.device
    sum_x = torch.zeros(weights[0].shape[1], dtype=torch.float64, device=device)
    sum_x2 = torch.zeros_like(sum_x)
    for weight in weights:
        value = weight.float()
        sum_x += value.sum(dim=0, dtype=torch.float64)
        sum_x2 += value.square().sum(dim=0, dtype=torch.float64)
    variance = ((sum_x2 - sum_x.square() / total) / (total - 1)).clamp_min(1e-16)
    w_std = variance.sqrt().float()
    act_rms = (hessian.diagonal().float() / max(float(count), 1.0)).clamp_min(1e-12).sqrt()
    return (w_std.pow(alpha) / act_rms.pow(1.0 - alpha)).clamp(1e-4, 1e4)


def _round_codes(weight: torch.Tensor, scale: torch.Tensor, qmin: int, qmax: int) -> torch.Tensor:
    return torch.round(weight / scale[:, None]).clamp(qmin, qmax).to(torch.int32)


def clip_search(weight: torch.Tensor, diagonal: torch.Tensor, bits: int, minimum: float,
                steps: int):
    """Choose each row's scale by Hessian-diagonal-weighted reconstruction error."""
    if weight.ndim != 2 or diagonal.shape != (weight.shape[1],):
        raise ValueError("clip_search shape mismatch")
    if not 0 < minimum <= 1 or steps < 1:
        raise ValueError("clip search needs 0 < minimum <= 1 and at least one step")
    qmin, qmax = (-8, 7) if bits == 4 else (-127, 127)
    amax = weight.abs().amax(dim=1)
    base = torch.where(amax > 0, amax / qmax, torch.ones_like(amax)).clamp_min(1e-30)
    best_scale = base.clone()
    best_error = torch.full_like(base, torch.inf)
    ratios = torch.linspace(1.0, minimum, steps, device=weight.device, dtype=torch.float32)
    for ratio in ratios:
        scale = base * ratio
        codes = _round_codes(weight, scale, qmin, qmax)
        error = ((weight - codes.float() * scale[:, None]).square() * diagonal).sum(dim=1)
        better = error < best_error
        best_error = torch.where(better, error, best_error)
        best_scale = torch.where(better, scale, best_scale)
    return _round_codes(weight, best_scale, qmin, qmax), best_scale


def flip_refine(codes: torch.Tensor, scale: torch.Tensor, target: torch.Tensor,
                hessian: torch.Tensor, bits: int, iterations: int) -> int:
    """Greedily apply the best one-code move per active row and sweep."""
    if iterations < 1 or codes.numel() == 0:
        return 0
    qmin, qmax = (-8, 7) if bits == 4 else (-127, 127)
    n_rows = codes.shape[0]
    diagonal = hessian.diagonal()
    scale2 = scale.square()
    reference = hessian @ target.float().T
    current = hessian @ (codes.float() * scale[:, None]).T
    active = torch.arange(n_rows, device=codes.device)
    sweeps = 0
    inf = torch.tensor(torch.inf, device=codes.device)
    for _ in range(iterations):
        sweeps += 1
        selected = codes[active]
        gradient = (reference[:, active] - current[:, active]).T
        step = scale[active, None]
        quad = scale2[active, None] * diagonal
        lin = (2 * step) * gradient
        delta_up = quad - lin
        delta_down = quad + lin
        delta_up = torch.where(selected < qmax, delta_up, inf)
        delta_down = torch.where(selected > qmin, delta_down, inf)
        choose_up = delta_up <= delta_down
        delta = torch.where(choose_up, delta_up, delta_down)
        best_delta, best_column = delta.min(dim=1)
        improving = best_delta < -1e-12
        if not improving.any():
            sweeps -= 1
            break
        local = torch.arange(len(active), device=codes.device)
        up = choose_up[local, best_column] & improving
        down = ~choose_up[local, best_column] & improving
        rows = active[up]
        columns = best_column[up]
        codes[rows, columns] += 1
        rows = active[down]
        columns = best_column[down]
        codes[rows, columns] -= 1
        moved = active[improving]
        columns = best_column[improving]
        direction = torch.where(choose_up[local, best_column][improving], 1.0, -1.0)
        change = scale[moved] * direction
        current[:, moved] += hessian.index_select(1, columns) * change[None, :]
        active = moved
    return sweeps


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    if codes.ndim != 2:
        raise ValueError("integer codes must be a matrix")
    if bits == 8:
        return codes.clamp(-127, 127).to(torch.int8).contiguous()
    if bits != 4 or codes.shape[1] % 8:
        raise ValueError("int4 codes need a column count divisible by eight")
    nibbles = (codes.clamp(-8, 7) & 0xF).to(torch.uint8)
    groups = nibbles.reshape(codes.shape[0], codes.shape[1] // 8, 8)
    return (groups[..., :4] | (groups[..., 4:] << 4)).reshape(codes.shape[0], -1).contiguous()


def unpack_codes(packed: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 8:
        return packed.to(torch.int32)
    groups = packed.reshape(packed.shape[0], -1, 4)
    lo = groups & 0xF
    hi = (groups >> 4) & 0xF
    codes = torch.cat((lo, hi), dim=-1).reshape(packed.shape[0], -1).to(torch.int32)
    return torch.where(codes >= 8, codes - 16, codes)


def weighted_error(target: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor,
                   diagonal: torch.Tensor) -> torch.Tensor:
    reconstructed = codes.float() * scale[:, None]
    return ((target - reconstructed).square() * diagonal).sum(dim=1)


class SaberIu8Linear(nn.Module):
    """Real-quantized forward used to propagate calibration through a decoder block."""

    def __init__(self, packed, scale, transform, bits, bias=None):
        super().__init__()
        self.bits = bits
        self.out_features = scale.numel()
        self.in_features = transform.numel()
        self.register_buffer("packed", packed.contiguous())
        self.register_buffer("weight_scale", scale.float().contiguous())
        self.register_buffer("transform", transform.float().contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rotated = hadamard32(x.float() * self.transform)
        activation_scale = (rotated.abs().amax(dim=-1) / 127).clamp_min(1e-30)
        activation = torch.round(rotated / activation_scale[..., None]).clamp(-127, 127)
        weight = unpack_codes(self.packed, self.bits).float()
        output = activation.float() @ weight.T
        output = (output * activation_scale[..., None]) * self.weight_scale
        if self.bias is not None:
            output = output + self.bias.float()
        return output.to(x.dtype)


@torch.no_grad()
def quantize(weight: torch.Tensor, hessian: torch.Tensor, count: int, transform: torch.Tensor,
             bits: int, clip_minimum: float, clip_steps: int, flips: int, ridge: float,
             metric: torch.Tensor | None = None):
    if weight.ndim != 2 or weight.shape[1] % 32 or bits not in (4, 8):
        raise ValueError("quantize needs a 32-aligned matrix and 4 or 8 bits")
    rotated = hadamard32(weight.float() / transform[None, :])
    if metric is None:
        metric = rotate_hessian(hessian, transform)
        if ridge > 0:
            metric = metric.clone()
            metric.diagonal().add_(ridge * metric.diagonal().mean())
    codes, scale = clip_search(rotated, metric.diagonal(), bits, clip_minimum, clip_steps)
    before = weighted_error(rotated, codes, scale, metric.diagonal()).sum()
    sweeps = flip_refine(codes, scale, rotated, metric, bits, flips)
    after = weighted_error(rotated, codes, scale, metric.diagonal()).sum()
    packed = pack_codes(codes, bits)
    stats = {
        "bits": bits,
        "rows": weight.shape[0],
        "columns": weight.shape[1],
        "count": count,
        "flip_sweeps": sweeps,
        "clip_diagonal_error_before": float(before.cpu()),
        "clip_diagonal_error_after": float(after.cpu()),
        "rotated_absmax": float(rotated.abs().max().cpu()),
        "scale_min": float(scale.min().cpu()),
        "scale_max": float(scale.max().cpu()),
    }
    return packed, scale.float(), stats
