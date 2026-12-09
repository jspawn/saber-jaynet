#!/usr/bin/env python3
"""Evaluate held-out Top-5 KL divergence, Top-1 agreement, and NLL vs BF16 for Qwen4-35B-A3B.

Runs on the strictly disjoint `jaynet_val_kl.pt` validation set (8 held-out JayNet agent eval
traces with assistant-token masks + 8 held-out general/code/reasoning/tool sequences):
  - `--mode bf16`: computes and caches exact BF16 top-K logits + target logprobs (`val_bf16_ref.pt`)
  - `--mode macaq --calib-dir <dir>`: runs the exact Saber MACaQ W4A8-iu8 forward pass using
    `layer_00.safetensors .. layer_39.safetensors` (+ optional `--nari-override <dir>`) and
    computes exact Top-5 KL, full-vocab KL (approx via top-64), Top-1 agreement, and NLL vs BF16
    broken down by `jaynet_agent` vs `general` domains.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import resource
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_macaq_calibrate import (
    moe_forward_quantized,
    qlinear_iu8,
    qlinear_tp2_colsplit,
)
from qwen4_pt import (
    CheckpointShards,
    PleTable,
    build_rope_cache,
    gdn_forward,
    hc_combine,
    hc_mix,
    moe_forward_bf16,
    ple_forward,
    qsa_forward,
)


def topk_kl_from_ref(
    logits_q: torch.Tensor,
    ref_ids: torch.Tensor,
    ref_logp: torch.Tensor,
    k: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact `KL(P_ref_topK || P_q)` (normalized over top-k ref support) and top-1 match.

    Matches standard top-5 KL quantization quality evaluation:
      p_ref = softmax(ref_top_k_logits)
      q_logp = log_softmax(logits_q)[ref_top_k_ids] (full-vocab log_softmax, or renormalized top-k)
    We report BOTH:
      - `kl_full`: sum_{i in top-k(ref)} p_ref_full(i) * (log p_ref_full(i) - log p_q_full(i))
      - `kl_top5_renorm`: KL(renorm_top5(ref) || renorm_top5(q))
    """
    logp_q = F.log_softmax(logits_q.float(), dim=-1)  # [M, V]
    q_at_ref = logp_q.gather(dim=-1, index=ref_ids[:, :k].long())  # [M, k]
    r_at_ref = ref_logp[:, :k].float()  # [M, k]

    # Renormalized top-k distributions (exact standard Top-5 KL)
    p_r = F.softmax(r_at_ref, dim=-1)
    log_p_r = F.log_softmax(r_at_ref, dim=-1)
    log_p_q = F.log_softmax(q_at_ref, dim=-1)
    kl_renorm = (p_r * (log_p_r - log_p_q)).sum(dim=-1)

    # Full-vocab weighted top-k KL contribution
    kl_full = (r_at_ref.exp() * (r_at_ref - q_at_ref)).sum(dim=-1)

    top1_q = logits_q.argmax(dim=-1)
    top1_match = (top1_q == ref_ids[:, 0].long()).float()
    return kl_renorm, kl_full, top1_match


_FP4_GRID = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)


def mxfp4_quant_dequant(w: torch.Tensor) -> torch.Tensor:
    """Exact MXFP4 (block-32 shared E8M0 power-of-2 scale + FP4 E2M1) fake-quant."""
    orig_shape = w.shape
    wf = w.float().reshape(-1, 32)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    # E8M0 exponent: scale = 2^ceil(log2(amax / 6.0)) (or MSE-optimal nearby power of 2; test both e and e-1)
    exp_ceil = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
    grid = _FP4_GRID.to(w.device)

    def q_with_exp(exp_val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc = torch.exp2(exp_val)
        scaled = wf / sc
        idx = (scaled.unsqueeze(-1) - grid).abs().argmin(dim=-1)
        dq = grid[idx] * sc
        err = (wf - dq).square().sum(dim=-1)
        return dq, err

    dq0, e0 = q_with_exp(exp_ceil)
    dq1, e1 = q_with_exp((exp_ceil - 1.0).clamp(-127.0, 127.0))
    dq = torch.where((e1 < e0).unsqueeze(-1), dq1, dq0)
    return dq.reshape(orig_shape).to(torch.bfloat16)


def fp8_e4m3_act(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric FP8 E4M3 activation quant/dequant matching Saber MXFP4 W4A8."""
    xf = x.float()
    sc = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1.0 / (448.0 * 512.0))
    q = (xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * sc).to(torch.bfloat16)


def mxfp4_linear(x: torch.Tensor, w_dq: torch.Tensor) -> torch.Tensor:
    return fp8_e4m3_act(x) @ w_dq.T


def moe_forward_mxfp4(
    bi: torch.Tensor,
    w: dict[str, torch.Tensor],
    e_gu_dq: torch.Tensor,
    e_dn_dq: torch.Tensor,
    s_g_dq: torch.Tensor,
    s_u_dq: torch.Tensor,
    s_dn_dq: torch.Tensor,
) -> torch.Tensor:
    t = bi.shape[0]
    router_logits = (bi @ w["mlp.gate.weight"].T).float()
    probs = F.softmax(router_logits, dim=-1)
    top_w, top_ids = torch.topk(probs, k=8, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    bi_q = fp8_e4m3_act(bi)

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
        gu = bi_q[toks] @ e_gu_dq[e].T
        act = (F.silu(gu[:, :512].float()) * gu[:, 512:].float()).to(torch.bfloat16)
        y_e = (fp8_e4m3_act(act) @ e_dn_dq[e].T).float() * wts.unsqueeze(-1)
        out.index_add_(0, toks, y_e)

    sg = torch.sigmoid((bi @ w["mlp.shared_expert_gate.weight"].T).float())
    s_g = bi_q @ s_g_dq.T
    s_u = bi_q @ s_u_dq.T
    s_act = (F.silu(s_g.float()) * s_u.float()).to(torch.bfloat16)
    s_out = (fp8_e4m3_act(s_act) @ s_dn_dq.T).float()
    return (out + sg * s_out).to(torch.bfloat16)


@torch.no_grad()
def run_forward_all_layers(
    checkpoint: Path,
    ple_dir: Path,
    seqs: list[dict],
    dev: torch.device,
    *,
    mode: str = "bf16",
    calib_dir: Path | None = None,
    nari_dir: Path | None = None,
) -> list[torch.Tensor]:
    """Stream all 40 layers + final HC and return final hidden states `[T_i, 2048]` BF16 on CPU."""
    shards = CheckpointShards(checkpoint)
    layer_types = shards.tc["layer_types"]
    eps = float(shards.tc.get("rms_norm_eps", 1e-6))
    max_len = max(int(s["input_ids"].numel()) for s in seqs)

    emb_w = shards.get("model.language_model.embed_tokens.weight", "cpu")
    x_seqs = [emb_w[s["input_ids"]].unsqueeze(1).expand(-1, 4, -1).contiguous() for s in seqs]
    del emb_w

    ple_table = PleTable(shards, ple_dir, layer=1)
    ple_embs = [ple_table.gather(s["input_ids"]) for s in seqs]
    ple_table.close()
    del ple_table
    gc.collect()

    cos, sin = build_rope_cache(max_len + 16, dev)
    t0 = time.perf_counter()

    for l, ltype in enumerate(layer_types):
        w = shards.load_layer(l, dev)
        st = None
        if calib_dir is not None:
            st = load_file(str(calib_dir / f"layer_{l:02d}.safetensors"), device=str(dev))
            if nari_dir is not None:
                ov_p = nari_dir / f"layer_{l:02d}.safetensors"
                if ov_p.is_file():
                    ov = load_file(str(ov_p), device=str(dev))
                    for k, v in ov.items():
                        if k in st:
                            st[k] = v
                        elif k.startswith(f"model.language_model.layers.{l}."):
                            w[k.split(f"layers.{l}.", 1)[1]] = v
                    del ov

        is_gdn = ltype == "linear_attention"
        mx_in = mx_out = mx_egu = mx_edn = mx_sg = mx_su = mx_sdn = None
        if mode == "mxfp4":
            if is_gdn:
                w_in = torch.cat([w["linear_attn.in_proj_qkv.weight"], w["linear_attn.in_proj_z.weight"]], dim=0)
                mx_in = mxfp4_quant_dequant(w_in)
                mx_out = mxfp4_quant_dequant(w["linear_attn.out_proj.weight"])
            else:
                w_in = torch.cat([w["self_attn.q_proj.weight"], w["self_attn.k_proj.weight"], w["self_attn.v_proj.weight"]], dim=0)
                mx_in = mxfp4_quant_dequant(w_in)
                mx_out = mxfp4_quant_dequant(w["self_attn.o_proj.weight"])
            mx_egu = torch.stack([mxfp4_quant_dequant(w["mlp.experts.gate_up_proj"][e]) for e in range(256)], dim=0)
            mx_edn = torch.stack([mxfp4_quant_dequant(w["mlp.experts.down_proj"][e]) for e in range(256)], dim=0)
            mx_sg = mxfp4_quant_dequant(w["mlp.shared_expert.gate_proj.weight"])
            mx_su = mxfp4_quant_dequant(w["mlp.shared_expert.up_proj.weight"])
            mx_sdn = mxfp4_quant_dequant(w["mlp.shared_expert.down_proj.weight"])

        for i in range(len(x_seqs)):
            x = x_seqs[i].to(dev)
            if l == 1:
                x = ple_forward(x, ple_embs[i].to(dev), w, eps=eps)
            bi, inj = hc_mix(
                x,
                w["attn_hyper_connection.hc_norm.weight"],
                w["attn_hyper_connection.input_mix_weight_down.weight"],
                w["attn_hyper_connection.input_mix_weight_up.weight"],
                w["attn_hyper_connection.block_inject_weight.weight"],
                eps=eps,
            )
            if mode == "bf16":
                blk = gdn_forward(bi, w, eps=eps) if is_gdn else qsa_forward(bi, w, cos, sin, eps=eps)
            elif mode == "mxfp4":
                if is_gdn:
                    blk = gdn_forward(
                        bi, w,
                        lin_qkvz=lambda a: mxfp4_linear(a, mx_in),
                        lin_out=lambda g: mxfp4_linear(g, mx_out),
                        eps=eps,
                    )
                else:
                    blk = qsa_forward(
                        bi, w, cos, sin,
                        lin_qkv=lambda a: mxfp4_linear(a, mx_in),
                        lin_o=lambda g: mxfp4_linear(g, mx_out),
                        eps=eps,
                    )
            else:
                had_t_in = st["had_t_in"]
                if is_gdn:
                    in_c = st["gdn.in_proj_qkvz.i8"] if "gdn.in_proj_qkvz.i8" in st else st["gdn.in_proj_qkvz.i4"]
                    out_c = st["gdn.out_proj.i8"] if "gdn.out_proj.i8" in st else st["gdn.out_proj.i4"]
                    blk = gdn_forward(
                        bi,
                        w,
                        lin_qkvz=lambda a: qlinear_iu8(a, in_c, st["gdn.in_proj_qkvz.ws"], had_t_in),
                        lin_out=lambda g: qlinear_tp2_colsplit(g, out_c, st["gdn.out_proj.ws"], st["had_t_out"]),
                        eps=eps,
                    )
                else:
                    in_c = st["attn.qkv.i8"] if "attn.qkv.i8" in st else st["attn.qkv.i4"]
                    out_c = st["attn.o_proj.i8"] if "attn.o_proj.i8" in st else st["attn.o_proj.i4"]
                    blk = qsa_forward(
                        bi,
                        w,
                        cos,
                        sin,
                        lin_qkv=lambda a: qlinear_iu8(a, in_c, st["attn.qkv.ws"], had_t_in),
                        lin_o=lambda g: qlinear_tp2_colsplit(g, out_c, st["attn.o_proj.ws"], st["had_t_o"]),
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
            if mode == "bf16":
                blk_moe = moe_forward_bf16(bi_m, w)
            elif mode == "mxfp4":
                blk_moe = moe_forward_mxfp4(bi_m, w, mx_egu, mx_edn, mx_sg, mx_su, mx_sdn)
            else:
                blk_moe = moe_forward_quantized(bi_m, w, st)
            x = hc_combine(x, blk_moe, inj_m)
            x_seqs[i] = x.cpu()

        if l == 1:
            ple_embs = None
        del w, st, mx_in, mx_out, mx_egu, mx_edn, mx_sg, mx_su, mx_sdn
        gc.collect()
        torch.cuda.empty_cache()
        if (l + 1) % 10 == 0:
            rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
            print(f"  layer {l + 1}/40 ({time.perf_counter() - t0:.1f}s, max_rss={rss_gb:.2f}GiB)", flush=True)

    # Final HC collapse
    hc_nw = shards.get("model.language_model.hyper_connection_mixer.hc_norm.weight", dev)
    if nari_dir is not None and (nari_dir / "globals.safetensors").is_file():
        gov = load_file(str(nari_dir / "globals.safetensors"), device=str(dev))
        if "model.language_model.hyper_connection_mixer.hc_norm.weight" in gov:
            hc_nw = gov["model.language_model.hyper_connection_mixer.hc_norm.weight"]
        del gov
    hc_wd = shards.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", dev)
    hc_wu = shards.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", dev)
    final_h = []
    for x_cpu in x_seqs:
        h, _ = hc_mix(x_cpu.to(dev), hc_nw, hc_wd, hc_wu, None, eps=eps)
        final_h.append(h.cpu())
    del x_seqs, hc_nw, hc_wd, hc_wu
    torch.cuda.empty_cache()
    shards.close()
    return final_h


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=Path("/srv/models/Qwen/Qwen4-35B-A3B"))
    ap.add_argument(
        "--ple-dir",
        type=Path,
        default=Path("/srv/models/saber-models/saber-packs/qwen4-35b-a3b-mxfp4-w4a8/ple"),
    )
    ap.add_argument("--val-dataset", type=Path, required=True)
    ap.add_argument("--ref-path", type=Path, required=True)
    ap.add_argument("--mode", choices=("bf16", "macaq", "mxfp4"), required=True)
    ap.add_argument("--calib-dir", type=Path, default=None)
    ap.add_argument("--nari-dir", type=Path, default=None)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device(args.device)
    ds = torch.load(args.val_dataset, map_location="cpu", weights_only=False)
    seqs = ds["sequences"]
    print(f"Running {args.mode} on {len(seqs)} held-out validation sequences...", flush=True)

    final_h = run_forward_all_layers(
        args.checkpoint,
        args.ple_dir,
        seqs,
        dev,
        mode=args.mode,
        calib_dir=args.calib_dir if args.mode == "macaq" else None,
        nari_dir=args.nari_dir if args.mode == "macaq" else None,
    )

    shards = CheckpointShards(args.checkpoint)
    lm_head = shards.get("lm_head.weight", dev)  # [248320, 2048] BF16
    if args.mode == "mxfp4":
        # Existing Saber MXFP4 pack uses lm_head_w4=true (chunked to stay < 1 GiB VRAM)
        out_lm = torch.empty_like(lm_head)
        for r0 in range(0, lm_head.shape[0], 16384):
            r1 = min(r0 + 16384, lm_head.shape[0])
            out_lm[r0:r1] = mxfp4_quant_dequant(lm_head[r0:r1])
        lm_head = out_lm
        del out_lm

    if args.mode == "bf16":
        refs = []
        for i, (s, h_cpu) in enumerate(zip(seqs, final_h)):
            # Shift-1 next-token prediction: position t predicts token t+1 where mask[t+1] is True
            ids = s["input_ids"]
            msk = s["mask"][1:]  # [T-1]
            pos = torch.nonzero(msk, as_tuple=False).squeeze(-1)
            tgt = ids[1:][pos]  # [M]
            top_ids_chunks = []
            top_logp_chunks = []
            nll_sum = 0.0
            for start in range(0, pos.numel(), 128):
                idx = pos[start : start + 128]
                t_chunk = tgt[start : start + 128].to(dev)
                h_in = fp8_e4m3_act(h_cpu[idx].to(dev)) if args.mode == "mxfp4" else h_cpu[idx].to(dev)
                logits = (h_in @ lm_head.T).float()
                logp = F.log_softmax(logits, dim=-1)
                nll_sum += float(-logp.gather(-1, t_chunk.unsqueeze(-1)).sum().item())
                tv, ti = torch.topk(logp, k=args.topk, dim=-1)
                top_ids_chunks.append(ti.to(torch.int32).cpu())
                top_logp_chunks.append(tv.to(torch.float16).cpu())
            refs.append(
                {
                    "domain": s["domain"],
                    "source_id": s["source_id"],
                    "pos": pos.to(torch.int32),
                    "tgt": tgt.to(torch.int32),
                    "top_ids": torch.cat(top_ids_chunks, dim=0),
                    "top_logp": torch.cat(top_logp_chunks, dim=0),
                    "nll_mean": nll_sum / max(int(pos.numel()), 1),
                    "count": int(pos.numel()),
                }
            )
        torch.save({"refs": refs}, args.ref_path)
        print(f"Saved BF16 reference logits to {args.ref_path}", flush=True)
        for group in ("jaynet_agent", "general"):
            sub = [r for r in refs if (r["domain"].startswith("jaynet_agent") == (group == "jaynet_agent"))]
            tot_c = sum(r["count"] for r in sub)
            nll = sum(r["nll_mean"] * r["count"] for r in sub) / max(tot_c, 1)
            print(f"  BF16 {group:14s}: tokens={tot_c:5d}, NLL={nll:.4f}, PPL={torch.exp(torch.tensor(nll)).item():.3f}", flush=True)
    else:
        ref_data = torch.load(args.ref_path, map_location="cpu", weights_only=False)["refs"]
        per_seq = []
        for s, h_cpu, ref in zip(seqs, final_h, ref_data):
            pos = ref["pos"].long()
            tgt = ref["tgt"].long()
            ref_ids = ref["top_ids"]
            ref_logp = ref["top_logp"]
            kl5_r_sum = 0.0
            kl5_f_sum = 0.0
            top1_sum = 0.0
            nll_sum = 0.0
            n = int(pos.numel())
            for start in range(0, n, 128):
                end = min(start + 128, n)
                idx = pos[start:end]
                t_chunk = tgt[start:end].to(dev)
                h_in = fp8_e4m3_act(h_cpu[idx].to(dev)) if args.mode == "mxfp4" else h_cpu[idx].to(dev)
                logits = (h_in @ lm_head.T).float()
                logp = F.log_softmax(logits, dim=-1)
                nll_sum += float(-logp.gather(-1, t_chunk.unsqueeze(-1)).sum().item())
                kl_r, kl_f, t1 = topk_kl_from_ref(
                    logits, ref_ids[start:end].to(dev), ref_logp[start:end].to(dev), k=5
                )
                kl5_r_sum += float(kl_r.sum().item())
                kl5_f_sum += float(kl_f.sum().item())
                top1_sum += float(t1.sum().item())
            per_seq.append(
                {
                    "domain": s["domain"],
                    "source_id": s["source_id"],
                    "count": n,
                    "kl_top5_renorm": kl5_r_sum / max(n, 1),
                    "kl_top5_full": kl5_f_sum / max(n, 1),
                    "top1_match": top1_sum / max(n, 1),
                    "nll_q": nll_sum / max(n, 1),
                    "nll_bf16": ref["nll_mean"],
                    "delta_nll": (nll_sum / max(n, 1)) - ref["nll_mean"],
                }
            )

        summary = {}
        for group in ("jaynet_agent", "general", "all"):
            if group == "all":
                sub = per_seq
            else:
                sub = [r for r in per_seq if (r["domain"].startswith("jaynet_agent") == (group == "jaynet_agent"))]
            tot_c = sum(r["count"] for r in sub)
            wavg = lambda key: sum(r[key] * r["count"] for r in sub) / max(tot_c, 1)
            summary[group] = {
                "tokens": tot_c,
                "kl_top5_renorm": round(wavg("kl_top5_renorm"), 5),
                "kl_top5_full": round(wavg("kl_top5_full"), 5),
                "top1_match": round(wavg("top1_match"), 4),
                "nll_bf16": round(wavg("nll_bf16"), 4),
                "nll_q": round(wavg("nll_q"), 4),
                "delta_nll": round(wavg("delta_nll"), 4),
            }
        print(json.dumps(summary, indent=2), flush=True)
        if args.out_json:
            args.out_json.write_text(json.dumps({"summary": summary, "per_seq": per_seq}, indent=2) + "\n")

    del lm_head
    shards.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
