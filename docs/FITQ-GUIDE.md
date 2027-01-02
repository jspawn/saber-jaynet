# Saber Engine — Native FitQ Guide

## Native formats in Saber JayNet v0.20.0

FITQ 1.0 uses one `.fitq` file. FITQ 2.0 uses `fitq_manifest.json` and its
safetensors shards. Keep the shard names, config, tokenizer and template
together. A directory with a Saber `manifest.json` selects the legacy pack
loader. Keep it separate from a new FITQ export.

For NemoChonk use [the dedicated launcher](../STARTSTOP.md#nemochonk-nano-95b-a7b-preview-tp2-native-fitq-ep2tp2).
For experimental Flash-Next FITQ set `PACK` to the model directory and use
`tools/serve_flashnext_native.sh`. The launcher defaults FITQ KV to BF16.
The engine resolves expert and per-layer embedding records across shards,
including scale data stored separately. A compact expert slab requires the
local experts to fit on both ranks. Check the boot log before assuming
all experts are GPU resident.

DFlash2 tap layers must match the target geometry. A drafter declaring
`dflash_config.stream_mean` uses the mean of four residual streams.
The 56-layer Agnes configuration uses YaRN. Its tap at layer 53 cannot
be served by the 48-layer Flash-Next model. See the
[release notes](releases/v0.20.0.md) for validation scope.

## Quick Start

Use the unified launcher [`tools/serve.sh`](../tools/serve.sh). It auto-detects the model family (`qwen4_moe`, `qwen3_5` Dense 27B, or `inkling2_loop`), discovers sibling FitQ D-Flash 2 drafters, and starts an OpenAI-compatible server on `:8080`:

```bash
# List all discovered .fitq models under $SABER_NVME/models
tools/serve.sh list

# Pull our flagship FITQ v1.0.3 Qwen4-35B-A3B target + anchored D-Flash 2 t6 drafter
tools/fetch_packs.sh qwen4

# Serve Qwen 4 MoE + auto-discovered FitQ D-Flash 2 drafter (zero repack)
tools/serve_qwen4.sh

# Or launch any .fitq model directly with the unified launcher:
tools/serve.sh \
  --model /mnt/nvme/models/fitq-qwen4/Qwen4-35B-A3B-FITQ \
  --drafter /mnt/nvme/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-FITQ-t6 \
  --vision lazy

# Serve Dense 27B (Qwen3.8-27B / qwen3_5) directly from .fitq (TP=2 or TP=1)
tools/serve.sh --model /path/to/Qwen3.8-27B-FITQ-4.00bpw --tp 2
tools/serve.sh --model /path/to/Qwen3.8-27B-FITQ-4.00bpw --drafter /path/to/27B-DFlash2-FITQ --tp 1

# Serve Inkling 2 directly from .fitq (TP=2 or TP=1) with D-Flash 2
tools/serve.sh --model /path/to/Inkling-2-Mini-FITQ --drafter /path/to/Inkling-DFlash2-FITQ --tp 2

# Stop any running Saber server
tools/serve.sh stop
```

Both a `.fitq` directory (containing `*.fitq` + `config.json` + tokenizer) and a direct path to a `.fitq` file are accepted anywhere `--pack` / `--model` / `--drafter` is passed.

---

## Native Zero-Repack Architecture (All Model Families)

Every Saber model plane reads `.fitq` directly in Rust (`crates/saber-mem/src/fitq.rs`, `#![forbid(unsafe_code)]`) with full `meta.signature` verification on open:

| Model Family | Target `.fitq` Path | D-Flash 2 Drafter `.fitq` Path | Vision Tower `.fitq` | TP Modes |
|---|---|---|---|---|
| **Qwen 4 MoE (`qwen4_moe` / `qwen4_exp`)** | Native `tqdmix` byte-gather for routed experts (zero trellis decode — native GPU trellis kernels `t2..t6`); `w8i` rotated int8 trunk (zero-requant on `plain8 rot=1/128`); in-memory MACaQ int4 shared experts; direct `int8row` PLE in pinned RAM | TP=2 distributed D-Flash 2 directly from `.fitq`: zero-requant fast path for `8.00bpw` (`plain8`), full Rust trellis decode for `6.00bpw` (`t6`); shares native `plain8` `lm_head` | Native 333-tensor `model.visual.*` (`exact` BF16 + `int8row` -> BF16 parallel decode) for `--fn-vision on` and `lazy` | TP=2 |
| **Dense 27B (`qwen3_5` / `Qwen3.8-27B`)** | Virtual `SBRPACK1` streaming adapter (`crates/saber-mem/src/fitq_pack.rs`) through `PackReader` + `Upload`: materializes `macaq_iu8/1` (Layout-17 W4 + Layout-18 W8 for `plain8`/`exact` linears) + exact BF16 `lm_head.w` record-by-record into VRAM (~150 MiB peak host RAM) | Virtual `macaq_iu8d/1` drafter streaming adapter (`aux_hidden_projection`, `context_kv`, 5 layers W4, `head.int2.{wq,s,zs}`, shared `embed` & `head.rerank.w` with deterministic SHA-256 matching) | Native resident (`--vision on`) and pinned-RAM streamed (`--vision lazy`) `model.visual.*` | TP=1, TP=2 |
| **Inkling 2 (`inkling2_loop`)** | Direct `.fitq` `Pack` + `PackReader`: dense tensors sharded via `PackPlan`, on-the-fly INK14 group-32 W8 trunk (`--ink-trunk w8|w8-head`), parallel on-the-fly `MXFP8_E8M0G32` expert upload (zero requant loss over FitQ) | Direct `.fitq` loading in `inkling2_df2.rs`: BF16 or on-the-fly INK14/INK50 group-32 W8 (`w8` & `iu8`) | Text-only (matches existing Inkling serve plane) | TP=1, TP=2 |

---

## Measured Performance (Dual Radeon AI PRO R9700, 2×32 GiB, 210 W cap)

Hermetic native `.fitq` boot (zero base pack, zero safetensors, zero disk repack):
- **Target:** [`Launch80/Qwen4-35B-A3B-FITQ`](https://huggingface.co/Launch80/Qwen4-35B-A3B-FITQ) (`32.74 GB` on disk, `20.22 GiB` text GPU weights, `0.0147` pooled KL, `95.92%` Top-1 / `99.92%` Top-5 vs BF16)
- **Drafter:** [`Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6`](https://huggingface.co/Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6) (`469 MB` on disk, `0.437 GiB` GPU weights, anchored `t6` D-Flash 2)
- **Cold boot to serving:** ~46 s (`10,240/10,240` experts VRAM-resident, PLE resident)
- **Single-stream decode (`b=1`):** **395–445 tok/s** (`10.2–10.5 ms` update p50; math `520 tok/s`, JSON `485 tok/s`, code `441 tok/s`)
- **8-way concurrent (`c=8`):** **861.9 tok/s aggregate** (**135.0 tok/s** median per-request decode)
- **Cold-cache prefill:** **12,152 tok/s** (`2k`) · **14,958 tok/s** (`8k`) · **14,831 tok/s** (`16k`) · **14,761 tok/s** (`32k`) · **13,988 tok/s** (`64k`)

---

## Credits & Attribution

FitQ container format, trellis codes (`t2`–`t6`), and public FitQ checkpoints are created by **Morrowmake** under the Apache-2.0 license. Saber Engine implements a clean-room Rust reader (`crates/saber-mem/src/fitq.rs`) directly from `FORMAT.md 1.0`.
