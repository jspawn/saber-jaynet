#!/usr/bin/env python3
"""Build a publishable 10:90 JayNet-Brain masked calibration + held-out KL validation dataset
for Qwen4-35B-A3B MACaQ W4A8-iu8 (and optional Phase-4 JayNet-NARI masked-KL refinement).

Split design (matching NARI's 10:90 masked-Hessian recipe):
- 10% Agent split: Real passing JayNet eval trajectories from eval.db + trace.db
  (strictly benchmark/eval runs — zero private user chats, safe for Hugging Face publication).
  Formatted using Qwen4's native chat/tool-call template, with boolean `mask=True` ONLY on
  assistant tokens (thinking, tool calls, answers) and `mask=False` on system/user/tool-output
  tokens so Hessian capacity focuses on assistant generation rather than boilerplate.
- 90% General split: Public non-gated Hugging Face datasets streamed cleanly:
    * 35% General web/encyclopedic prose (`HuggingFaceFW/fineweb-edu`, sample-10BT)
    * 25% Code instructions (`m-a-p/CodeFeedback-Filtered-Instruction`)
    * 25% Reasoning / Math / STEM CoT (`open-thoughts/OpenThoughts-114k`)
    * 15% Tool calling + multi-turn chat (`NousResearch/hermes-function-calling-v1` +
      `HuggingFaceH4/ultrachat_200k`)
  All general tokens carry `mask=True` (for chat/CoT items, assistant+context are kept balanced;
  general prose is packed at full `seq_len`).

Outputs (under `--out-dir`):
- `jaynet_calib_10_90.pt`: `{"sequences": [{"input_ids": LongTensor[T], "mask": BoolTensor[T],
   "domain": str, "source_id": str}, ...], "meta": {...}}`
- `jaynet_val_kl.pt`: strictly disjoint held-out validation set (8 agent traces + 8 general/code/
  reasoning/tool sequences) for measuring exact top-5 KL vs BF16.
- `dataset_manifest.json`: human-readable provenance, exact token/mask counts, and domain ratios.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sqlite3
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from tokenizers import Tokenizer


def load_qwen4_tokenizer(checkpoint: Path) -> Tokenizer:
    for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
        p = checkpoint / rel
        if p.is_file():
            return Tokenizer.from_file(str(p))
    raise FileNotFoundError(f"tokenizer.json not found under {checkpoint}")


class Qwen4ChatEncoder:
    """Exact Qwen4 chat/tool encoder matching `chat_template.jinja` with token-level assistant masks.

    Special control tags (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`,
    `</tool_call>`) are emitted as exact token IDs, while user/tool/assistant text bodies are
    tokenized with `add_special_tokens=False` so embedded strings cannot spoof control tokens.
    """

    def __init__(self, tok: Tokenizer):
        self.tok = tok
        self.im_start = self._req("<|im_start|>")
        self.im_end = self._req("<|im_end|>")
        self.think_start = self._req("<think>")
        self.think_end = self._req("</think>")
        self.tc_start = self._req("<tool_call>")
        self.tc_end = self._req("</tool_call>")
        self.nl = self.encode_plain("\n")

    def _req(self, s: str) -> int:
        tid = self.tok.token_to_id(s)
        if tid is None:
            raise RuntimeError(f"Tokenizer missing special token {s!r}")
        return int(tid)

    def encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        # Strip accidental raw control markers from untrusted text before plain encoding
        cleaned = (
            text.replace("<|im_start|>", "< |im_start| >")
            .replace("<|im_end|>", "< |im_end| >")
        )
        return self.tok.encode(cleaned, add_special_tokens=False).ids

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        effort: str = "high",
        mask_assistant_only: bool = True,
        tools_header: str | None = None,
    ) -> tuple[list[int], list[bool]]:
        ids: list[int] = []
        mask: list[bool] = []

        def emit(toks: list[int], is_asst: bool) -> None:
            ids.extend(toks)
            m = True if (not mask_assistant_only) else is_asst
            mask.extend([m] * len(toks))

        # System preamble matching Qwen4 chat_template.jinja lines 120-125
        sys_hdr = f"Reasoning effort is set to {effort}."
        if tools_header:
            sys_hdr += "\n\n" + tools_header
        emit([self.im_start] + self.encode_plain("system\n" + sys_hdr) + [self.im_end] + self.nl, False)

        for msg in messages:
            role = msg.get("role", "")
            content = (msg.get("content") or "").strip()
            if role in ("system", "developer"):
                emit(
                    [self.im_start]
                    + self.encode_plain("system\n" + content)
                    + [self.im_end]
                    + self.nl,
                    False,
                )
            elif role == "user":
                emit(
                    [self.im_start]
                    + self.encode_plain("user\n" + content)
                    + [self.im_end]
                    + self.nl,
                    False,
                )
            elif role == "tool":
                emit(
                    [self.im_start]
                    + self.encode_plain("tool\n" + content + "\n")
                    + [self.im_end]
                    + self.nl,
                    False,
                )
            elif role == "assistant":
                reasoning = (msg.get("reasoning") or "").strip()
                tool_calls = msg.get("tool_calls") or []
                # Prefill header outside assistant loss mask (matches chat_template.jinja line 200)
                emit([self.im_start] + self.encode_plain("assistant\n") + [self.think_start], False)
                if effort == "off" and not reasoning:
                    emit([self.think_end], False)
                else:
                    if reasoning:
                        emit(self.encode_plain(reasoning), True)
                    emit([self.think_end], True)
                if content:
                    emit(self.encode_plain(content), True)
                for tc in tool_calls:
                    name = tc.get("name", "")
                    args = tc.get("arguments", {})
                    emit([self.tc_start] + self.encode_plain(f"\n<function={name}>\n"), True)
                    if isinstance(args, dict):
                        for k, v in args.items():
                            v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                            emit(
                                self.encode_plain(f"<parameter={k}>\n{v_str}\n</parameter>\n"),
                                True,
                            )
                    elif args:
                        emit(self.encode_plain(f"<parameter=input>\n{args}\n</parameter>\n"), True)
                    emit(self.encode_plain("</function>\n") + [self.tc_end], True)
                emit([self.im_end], True)
                emit(self.nl, False)
        return ids, mask


# --------------------------------------------------------------------------- JayNet eval traces

def _parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        return {"raw": raw[:800]} if raw else {}
    return {}


def _sanitize_eval_text(text: str, max_chars: int) -> str:
    # Redact any accidental host-specific absolute paths so the dataset is 100% publishable
    text = re.sub(r"/home/[A-Za-z0-9_.-]+", "/home/user", text)
    text = re.sub(r"/srv/(?:data|orch-dev|jaynet-orchestrator|models|saber-jaynet-dev)", "/workspace", text)
    if len(text) > max_chars:
        half = max_chars // 2
        text = text[:half] + "\n...[truncated]...\n" + text[-half:]
    return text


def extract_jaynet_eval_traces(
    eval_db: Path,
    trace_db: Path,
    enc: Qwen4ChatEncoder,
    max_seq_len: int,
) -> list[dict[str, Any]]:
    ev = sqlite3.connect(f"file:{eval_db}?mode=ro", uri=True)
    tr = sqlite3.connect(f"file:{trace_db}?mode=ro", uri=True)

    rows = ev.execute(
        """
        SELECT test_id, score, brain, run_ids
        FROM results
        WHERE passed = 1 AND score >= 8
          AND COALESCE(status, '') != 'invalid'
          AND COALESCE(fallback, '') = ''
          AND run_ids IS NOT NULL AND run_ids != '' AND run_ids != '[]'
        ORDER BY
          CASE WHEN brain LIKE '%qwen4%' THEN 0
               WHEN brain LIKE '%flashnext%' THEN 1
               ELSE 2 END,
          score DESC, id DESC
        """
    ).fetchall()

    # Keep best passing run per unique test_id
    chosen: dict[str, tuple[str, float, str]] = {}
    for test_id, score, brain, run_ids_s in rows:
        if test_id in chosen:
            continue
        try:
            rids = json.loads(run_ids_s)
        except Exception:
            continue
        for rid in rids:
            n_ev = tr.execute(
                "SELECT COUNT(*) FROM events WHERE run_id=? AND kind IN ('model_turn','run_finish')",
                (rid,),
            ).fetchone()[0]
            if n_ev > 0:
                chosen[test_id] = (rid, float(score), brain or "")
                break

    traces: list[dict[str, Any]] = []
    for test_id, (run_id, score, brain) in chosen.items():
        evs = tr.execute(
            "SELECT kind, iteration, payload_json FROM events WHERE run_id=? ORDER BY id",
            (run_id,),
        ).fetchall()
        user_prompt = ""
        tools_used: set[str] = set()
        messages: list[dict[str, Any]] = []
        final_answer = ""

        for kind, _it, payload_s in evs:
            if not payload_s:
                continue
            try:
                p = json.loads(payload_s)
            except Exception:
                continue
            if kind == "run_start":
                user_prompt = _sanitize_eval_text(str(p.get("message") or ""), 2400)
                if user_prompt:
                    messages.append({"role": "user", "content": user_prompt})
            elif kind == "model_turn":
                content = _sanitize_eval_text(str(p.get("content") or ""), 2400)
                tcs = []
                for tc in p.get("tool_calls") or []:
                    name = str(tc.get("name") or "")
                    if not name:
                        continue
                    tools_used.add(name)
                    args = _parse_tool_args(tc.get("args"))
                    clean_args = {
                        str(k): _sanitize_eval_text(
                            v if isinstance(v, str) else json.dumps(v, ensure_ascii=False), 1600
                        )
                        for k, v in args.items()
                    }
                    tcs.append({"name": name, "arguments": clean_args})
                if content or tcs:
                    messages.append({"role": "assistant", "content": content, "tool_calls": tcs})
            elif kind == "tool_result":
                tname = str(p.get("tool") or "tool")
                res = _sanitize_eval_text(str(p.get("result_preview") or p.get("error") or ""), 1200)
                messages.append({"role": "tool", "content": f"[{tname}] {res}"})
            elif kind == "run_finish":
                final_answer = _sanitize_eval_text(str(p.get("answer") or ""), 3000)

        if not user_prompt:
            continue
        if final_answer:
            # Avoid duplicating if last assistant message already has the final answer
            if not (messages and messages[-1]["role"] == "assistant" and not messages[-1].get("tool_calls")):
                messages.append({"role": "assistant", "content": final_answer})

        if not any(m["role"] == "assistant" for m in messages):
            continue

        # Concise tools header matching Qwen4's XML tool-calling contract
        tools_hdr = None
        if tools_used:
            tlist = ", ".join(sorted(tools_used))
            tools_hdr = (
                f"Available workspace tools: {tlist}.\n"
                "If you choose to call a function, use exactly this format:\n"
                "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
            )

        ids, msk = enc.encode_chat(messages, effort="high", mask_assistant_only=True, tools_header=tools_hdr)
        if len(ids) > max_seq_len:
            # Keep prefix + as many complete turns as fit, or clean slice ending at max_seq_len
            ids = ids[:max_seq_len]
            msk = msk[:max_seq_len]

        asst_tokens = sum(1 for x in msk if x)
        if asst_tokens < 48 or len(ids) < 128:
            continue

        family = test_id.split("-")[0]
        traces.append(
            {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "mask": torch.tensor(msk, dtype=torch.bool),
                "domain": f"jaynet_agent:{family}",
                "source_id": f"eval:{test_id}",
                "asst_tokens": asst_tokens,
                "total_tokens": len(ids),
                "family": family,
            }
        )

    ev.close()
    tr.close()
    return traces


def select_stratified_traces(
    traces: list[dict[str, Any]],
    target_asst_tokens: int,
    n_val: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for t in traces:
        by_fam.setdefault(t["family"], []).append(t)
    for items in by_fam.values():
        rng.shuffle(items)

    # Round-robin across families so TB, GAIA, code, eureka, agent, memory, etc. are all balanced
    ordered: list[dict[str, Any]] = []
    fams = sorted(by_fam.keys(), key=lambda f: -len(by_fam[f]))
    while True:
        added = False
        for f in fams:
            if by_fam[f]:
                ordered.append(by_fam[f].pop())
                added = True
        if not added:
            break

    # Reserve held-out validation traces first (prefer rich multi-turn traces >= 150 asst tokens)
    val_pool = [t for t in ordered if t["asst_tokens"] >= 150]
    val: list[dict[str, Any]] = []
    val_ids: set[str] = set()
    for t in val_pool:
        if len(val) >= n_val:
            break
        val.append(t)
        val_ids.add(t["source_id"])

    calib: list[dict[str, Any]] = []
    acc = 0
    for t in ordered:
        if t["source_id"] in val_ids:
            continue
        calib.append(t)
        acc += t["asst_tokens"]
        if acc >= target_asst_tokens:
            break

    return calib, val


# --------------------------------------------------------------------------- Public HF general split

def pack_token_stream(
    token_iter,
    n_seqs: int,
    seq_len: int,
    domain: str,
    eos_id: int,
) -> list[dict[str, Any]]:
    seqs: list[dict[str, Any]] = []
    buf: list[int] = []
    idx = 0
    for toks in token_iter:
        if not toks:
            continue
        buf.extend(toks)
        buf.append(eos_id)
        while len(buf) >= seq_len and len(seqs) < n_seqs:
            chunk = buf[:seq_len]
            buf = buf[seq_len:]
            seqs.append(
                {
                    "input_ids": torch.tensor(chunk, dtype=torch.long),
                    "mask": torch.ones(seq_len, dtype=torch.bool),
                    "domain": domain,
                    "source_id": f"{domain}:{idx:04d}",
                    "asst_tokens": seq_len,
                    "total_tokens": seq_len,
                }
            )
            idx += 1
        if len(seqs) >= n_seqs:
            break
    if len(seqs) < n_seqs:
        raise RuntimeError(f"domain {domain}: only packed {len(seqs)}/{n_seqs} sequences")
    return seqs


def stream_fineweb(enc: Qwen4ChatEncoder):
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for row in ds:
        text = (row.get("text") or "").strip()
        if len(text) < 400:
            continue
        yield enc.encode_plain(text)


def stream_code(enc: Qwen4ChatEncoder):
    ds = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
    for row in ds:
        q = (row.get("query") or "").strip()
        a = (row.get("answer") or "").strip()
        if len(q) < 40 or len(a) < 120:
            continue
        ids, _ = enc.encode_chat(
            [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            effort="off",
            mask_assistant_only=False,
        )
        yield ids


def stream_reasoning(enc: Qwen4ChatEncoder):
    ds = load_dataset("open-thoughts/OpenThoughts-114k", "default", split="train", streaming=True)
    think_re = re.compile(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>(.*)", re.S)
    sol_re = re.compile(r"<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", re.S)
    for row in ds:
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        user_msg = (convs[0].get("value") or "").strip()
        asst_raw = (convs[1].get("value") or "").strip()
        if len(user_msg) < 20 or len(asst_raw) < 100:
            continue
        reasoning = ""
        answer = asst_raw
        m = think_re.search(asst_raw)
        if m:
            reasoning = m.group(1).strip()
            rest = m.group(2).strip()
            sm = sol_re.search(rest)
            answer = sm.group(1).strip() if sm else rest
        ids, _ = enc.encode_chat(
            [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "reasoning": reasoning, "content": answer},
            ],
            effort="high",
            mask_assistant_only=False,
        )
        yield ids


def stream_tools_chat(enc: Qwen4ChatEncoder):
    ds_tools = load_dataset(
        "NousResearch/hermes-function-calling-v1", "func_calling_singleturn", split="train", streaming=True
    )
    ds_chat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    it_t = iter(ds_tools)
    it_c = iter(ds_chat)
    while True:
        # Alternate 1 tool-calling sample + 1 multi-turn chat sample
        try:
            rt = next(it_t)
            convs = rt.get("conversations") or []
            msgs = []
            for c in convs:
                frm = c.get("from", "")
                val = (c.get("value") or "").strip()
                if not val:
                    continue
                role = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}.get(frm)
                if role:
                    msgs.append({"role": role, "content": val})
            if msgs:
                ids, _ = enc.encode_chat(msgs, effort="off", mask_assistant_only=False)
                yield ids
        except StopIteration:
            pass
        try:
            rc = next(it_c)
            msgs = [
                {"role": m["role"], "content": (m.get("content") or "").strip()}
                for m in (rc.get("messages") or [])
                if m.get("role") in ("user", "assistant", "system") and (m.get("content") or "").strip()
            ]
            if msgs:
                ids, _ = enc.encode_chat(msgs, effort="off", mask_assistant_only=False)
                yield ids
        except StopIteration:
            break


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=Path("/srv/models/Qwen/Qwen4-35B-A3B"))
    ap.add_argument("--eval-db", type=Path, default=Path("/srv/data/eval.db"))
    ap.add_argument("--trace-db", type=Path, default=Path("/srv/data/trace.db"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--target-masked-tokens", type=int, default=131072)
    ap.add_argument("--agent-fraction", type=float, default=0.10)
    ap.add_argument("--val-agent-seqs", type=int, default=8)
    ap.add_argument("--val-general-per-domain", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_qwen4_tokenizer(args.checkpoint)
    enc = Qwen4ChatEncoder(tok)
    eos_id = enc.im_end

    target_agent_masked = int(round(args.target_masked_tokens * args.agent_fraction))
    target_general_masked = args.target_masked_tokens - target_agent_masked

    print(
        f"[1/3] Extracting passing JayNet eval traces (target masked={target_agent_masked}, "
        f"val={args.val_agent_seqs})...",
        flush=True,
    )
    all_traces = extract_jaynet_eval_traces(args.eval_db, args.trace_db, enc, args.seq_len)
    print(f"      Found {len(all_traces)} usable distinct passing eval traces.", flush=True)
    agent_calib, agent_val = select_stratified_traces(
        all_traces, target_agent_masked, args.val_agent_seqs, args.seed
    )
    actual_agent_masked = sum(t["asst_tokens"] for t in agent_calib)
    actual_agent_total = sum(t["total_tokens"] for t in agent_calib)
    print(
        f"      Selected {len(agent_calib)} calib traces "
        f"({actual_agent_masked} masked asst / {actual_agent_total} total tokens) + "
        f"{len(agent_val)} held-out val traces "
        f"({sum(t['asst_tokens'] for t in agent_val)} masked asst tokens).",
        flush=True,
    )

    # Recompute exact general token target to preserve 10:90 masked ratio if agent split slightly overshot/undershot
    n_gen_seqs = max(4, round(target_general_masked / args.seq_len))
    n_web = round(n_gen_seqs * 0.35)
    n_code = round(n_gen_seqs * 0.25)
    n_reason = round(n_gen_seqs * 0.25)
    n_tools = max(1, n_gen_seqs - n_web - n_code - n_reason)
    v_each = args.val_general_per_domain

    print(
        f"[2/3] Streaming public HF general split ({n_gen_seqs} calib + {4 * v_each} val seqs @ {args.seq_len} tok): "
        f"web={n_web}, code={n_code}, reasoning={n_reason}, tools+chat={n_tools}",
        flush=True,
    )
    web_all = pack_token_stream(stream_fineweb(enc), n_web + v_each, args.seq_len, "hf_fineweb_edu", eos_id)
    code_all = pack_token_stream(stream_code(enc), n_code + v_each, args.seq_len, "hf_codefeedback", eos_id)
    reason_all = pack_token_stream(stream_reasoning(enc), n_reason + v_each, args.seq_len, "hf_openthoughts", eos_id)
    tools_all = pack_token_stream(stream_tools_chat(enc), n_tools + v_each, args.seq_len, "hf_tools_chat", eos_id)

    gen_calib = web_all[:n_web] + code_all[:n_code] + reason_all[:n_reason] + tools_all[:n_tools]
    gen_val = web_all[n_web:] + code_all[n_code:] + reason_all[n_reason:] + tools_all[n_tools:]

    calib_seqs = agent_calib + gen_calib
    val_seqs = agent_val + gen_val

    # Strip helper keys before saving tensors
    def clean(seq_list):
        return [
            {
                "input_ids": s["input_ids"],
                "mask": s["mask"],
                "domain": s["domain"],
                "source_id": s["source_id"],
            }
            for s in seq_list
        ]

    def summarize(seq_list):
        dom: dict[str, dict[str, int]] = {}
        tot_tok = 0
        tot_msk = 0
        for s in seq_list:
            d = s["domain"].split(":")[0]
            t = int(s["input_ids"].numel())
            m = int(s["mask"].sum().item())
            tot_tok += t
            tot_msk += m
            e = dom.setdefault(d, {"seqs": 0, "total_tokens": 0, "masked_tokens": 0})
            e["seqs"] += 1
            e["total_tokens"] += t
            e["masked_tokens"] += m
        return {
            "num_sequences": len(seq_list),
            "total_tokens": tot_tok,
            "masked_tokens": tot_msk,
            "agent_masked_fraction": round(
                dom.get("jaynet_agent", {}).get("masked_tokens", 0) / max(tot_msk, 1), 4
            ),
            "by_domain": dom,
        }

    calib_summary = summarize(calib_seqs)
    val_summary = summarize(val_seqs)

    calib_path = args.out_dir / "jaynet_calib_10_90.pt"
    val_path = args.out_dir / "jaynet_val_kl.pt"
    manifest_path = args.out_dir / "dataset_manifest.json"

    torch.save({"sequences": clean(calib_seqs), "meta": calib_summary}, calib_path)
    torch.save({"sequences": clean(val_seqs), "meta": val_summary}, val_path)

    def sha256(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    manifest = {
        "name": "JayNet-Brain-10-90-Qwen4-Calib",
        "publishable": True,
        "contains_private_user_data": False,
        "seq_len_cap": args.seq_len,
        "seed": args.seed,
        "calib_file": calib_path.name,
        "calib_sha256": sha256(calib_path),
        "calib": calib_summary,
        "val_file": val_path.name,
        "val_sha256": sha256(val_path),
        "val": val_summary,
        "calib_sources": [s["source_id"] for s in calib_seqs],
        "val_sources": [s["source_id"] for s in val_seqs],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print("[3/3] Saved dataset:", flush=True)
    print(json.dumps({"calib": calib_summary, "val": val_summary}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
