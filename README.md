# Saber JayNet

A [JayNet](https://github.com/jspawn/jaynet_orchestrator)-oriented fork of [GGZ14's Saber Engine](https://github.com/GGZ14/saber-engine) (synced through upstream `26.18.1.1`, with PR #18/#19 MTP prefill hardening in `v0.18.3`).

**[v0.20.0](docs/releases/v0.20.0.md)** adds NemoChonk prefix reuse across both GPUs, explicit reasoning controls and cached-token metrics. The experimental Flash-Next path gains sharded FITQ 2.0 expert loading, YaRN and stream-mean DFlash2 taps. See the [native launcher guide](STARTSTOP.md) for usage and the cache parity check.

**Thank you to GGZ14 and all Saber contributors for designing, building, and publishing the original engine.** This fork keeps the upstream implementation and its documentation available while adding host-native operation, JayNet-facing serving behavior, and several experimental model ports. It is not an official GGZ14 release.

## What this fork adds

- **Native ROCm builds and serving:** build and run directly on Linux with Cargo, a host ROCm runtime, and the shipped `gfx1201` code objects. Docker and Podman are not required by the `tools/*_native.sh` launchers; the upstream container workflow remains available.
- **JayNet integration:** foreground launchers, loopback serving where supported, coordinated TP2 shutdown, hardened fatal teardown / prefill-sync handling, raised `NOFILE` soft ulimit (`65536`) for multi-shard Flash-Next checkpoints, health/model/metrics endpoints, OpenAI-compatible tool calling and tool-result history, streaming, usage accounting, and `cached_tokens` telemetry. The JayNet preset and process-manager glue lives in [JayNet Orchestrator](https://github.com/jspawn/jaynet_orchestrator).
- **Model, FITQ, and pack tooling:** additional configuration parsers, pack planners/builders (including `saber occamy-w4a8-pack` and `saber occamy-mtp-w4a8-pack`), model executors, persistent servers, HIP kernels, and prebuilt GPU code objects — including native single-process dual-GPU FITQ EP=2/TP=2 execution for **NemoChonk-Nano-95B-A7B-Preview** (`nemochonk-serve` + `tools/serve_nemochonk_native.sh`) and a native `gfx1201` GPU decoder for target-only **dense 27B FITQ** checkpoints (`SABER_DENSE_FITQ=1`, zero CPU repack).
- **Serving, parsing, and caching improvements:** incremental streaming tool-argument parsing (closed `<parameter=...>` caching, direct schema coercion, and bare `True`/`False` boolean parsing for Qwen4), forced `tool_choice` and stop-string abort fixes, failed-admission rollback and lost-worker reply reporting (`v0.18.2`), MTP prefill chunk sync and MTP prefill-batch clamping (`v0.18.3`), symmetric 2-CCD SMT-2 `--fn-pin auto` topology support, sampled speculative-verification parity, penalty/logprob support in the model-specific servers, DaisyRose leading-system (`CutKind::Sys`) and dual-cut `snap_points` prefix caching, and Flash-Next assistant-boundary tree cuts (`--fn-prefix-tree-cuts asst`), drive-cache key isolation (`pcache_tree_tag`), trailing-system template, and `cached_tokens` reporting.
- **TP2 W4A8, FITQ & Occamy performance work:** `macaq_iu8` split-K / Row-3 kernel hardening (`SABER_IU8_KS_TARGET`), 1.09 GiB TP2 IPC `ar_scratch` VRAM reclamation, bit-exact P27-1d split prefill AllReduce overlap for `gemm_i4a8`/`gemm_i8a8`, overlapped expert verification & parallel aligned FITQ output-head conversion on Flash-Next/Qwen4, and Occamy MXFP4 W4A8 + W4A8-MTP (`v0.10.0`–`v0.11.1`) with zero-rollback multi-row GDN / causal Attention verify, batched seam sampling, HIP-Graph capture, and multi-split (`splits=64`) KV decode attention.
- **Native kernel development:** the `saber-kbuild --host` path and model-specific numerical probes, parity harnesses, and performance diagnostics.

The additional ports are experimental, mostly text-only (Qwen4 FITQ/legacy packs and Flash-Next support vision), and primarily target two AMD Radeon AI PRO R9700 GPUs. Model weights and packs are not bundled. Host builds and the selected Rust/Python test suites pass; not every model and configuration has completed GPU acceptance from the unified tree.

## Additional experimental models

| Model | Support in this fork | Current scope |
|---|---|---|
| **NemoChonk-Nano-95B-A7B-Preview** (Mistral 5) | Native single-process dual-GPU **FITQ EP=2/TP=2** server (`nemochonk-serve`, `tools/serve_nemochonk_native.sh`): 40 blocks (32 GDP linear attention + 8 DSA sparse MQA attention), 3-stream wide residuals, 512-expert latent MoE (top-10 active), Tekken v15 262K vocab, hardened rank-failure handling, cancellation, and native Mistral5 tool selection | FITQ 1.0 or 2.0, optional DFlash2 and six in-memory prefix checkpoints at default context; text-only, `MAX_SEQS=1` |
| **Dense 27B FITQ** (e.g. Hemmingway 1.5) | Native `gfx1201` GPU FITQ tile decoder (`SABER_DENSE_FITQ=1`, `prebuilt/gfx1201/dense_fitq`) via `tools/serve_27b_native.sh --tp 2` — direct `t3p5`/`t4`/`t5`/`t6`/`plain8` decoding with exact BF16 BA projections and no CPU repack to MACaQ | Target-only (`DRAFT=`); opt-in per process via `SABER_DENSE_FITQ=1` (unset or `0` keeps CPU MACaQ conversion) |
| [DaisyRose-27B](https://huggingface.co/RadixArk/DaisyRose-27B) | TP2 serving from self-contained MXFP4 or locally calibrated MACaQ W4A8-iu8 packs with BF16 heads, DFlash2 (`ancestor9` greedy + sampled tree verification, deferred drafter store), `SABER_IU8_KS_TARGET=32`, bit-exact P27-1d split prefill AllReduce overlap, `-1.09 GiB` TP2 IPC scratch reclamation, trailing-system chat template, and dual-cut leading-system + conversation-boundary prefix snapshots | W4A8/DFlash passed serving, fixed-prompt parity, full GSM8K (1,286/1,319), six 32K/120K needle probes, and forced `tool_choice` / streaming tool-arg fixes. 262,144-token default context with ~18.8 GiB/rank KV headroom |
| [Ripple-65B-Preview](https://huggingface.co/ricursiveAI/Ripple-65B-Preview) + [DFlash2](https://huggingface.co/ricursiveAI/Ripple-65B-Preview-DFlash2) | TP2 target/drafter execution, FP8 KV, sampling/logprobs, OpenAI tool history, streaming, and conversation-prefix reuse | 131,072-token configured maximum; NVFP4-to-MXFP4 target conversion and BF16-to-FP8 drafter conversion are lossy |
| [Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1) | TP2 model/config support, self-contained MXFP4 pack, HIP attention kernels, and a persistent OpenAI-compatible server | Experimental MXFP4 port with a 262,144-token configured context |
| [Occamy 1.0](https://huggingface.co/Accio-Lab/occamy-1.0) | TP2 **MXFP4 W4A8** (`saber occamy-w4a8-pack`, 17.97 GiB self-contained pack) + **W4A8-MTP** (`saber occamy-mtp-w4a8-pack`, 430 MiB, `SPEC_DEPTH=2`) with zero-rollback multi-row GDN & causal Attention verify, batched seam sampling, HIP-Graph capture (`--no-capture` opt-out), multi-split (`splits=64`) KV decode attention, device-resident prefix caching with `cached_tokens` telemetry, and legacy FP8/BF16 fallback | Measured on 2× R9700 (`v0.11.1`, W4A8 + W4A8-MTP `spec_depth=2`): **236.6 tok/s @ 2K** and **223.9 tok/s @ 16K** decode, **252–260 tok/s** greedy code, **~199 tok/s** sampled chat, and **0.36 s** tool calls at 262,144 configured context |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) + [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Upstream native **FITQ v1.0.3 + D-Flash 2 `t6`** (`TP=2` and 1-GPU `TP=1`, 1M ctx, native vision, batched ragged prefill) via `tools/serve_qwen4_native.sh`, plus legacy JayNet MACaQ W4A8-iu8 / MXFP4 W4A8 packs with test-time MoE top-k (`--moe-topk 16 --moe-eq4`) | Upstream FITQ v1.0.3 is preferred (`0.0147` KL, 419+ tok/s `b=1` / 998 tok/s `c=8` TP=2; 317 tok/s `b=1` TP=1); legacy JayNet packs remain supported via `serve_qwen4_native.sh` |
| [Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) | Native recurrent-depth adapter on stock Flash-Next trunk8 pack (`--fn-loop-adapter`, `--fn-loop-passes T`, `--fn-loop-cd-omega`, env `FN_LOOP_ADAPTER` / `FN_LOOP_PASSES` / `FN_LOOP_CD_OMEGA` in `tools/serve_flashnext_native.sh`): pre-folded 4-stream Hyper-Connections workspace entry & cross-pass mixer (`flashnext_loop.hip` / `flashnext_loop.hsaco`), 210 TP2-sharded rank-16 per-pass/coda LoRA hooks (zero extra AllReduces), per-pass GDN/QSA KV state scaling (`49 + 16*(T-1)` logical layers), loop-aware FN43 staging ring, prefix tree, HIP-Graph capture, and MTP-3 speculative decoding | Measured on 2× R9700 (`T=2`, HIP Graphs ON, MTP-3 ON, FP8 KV, `--fn-vision lazy`): **139.6 tok/s** sustained decode (**3.21 tok/step**, 73.6% MTP-3 acceptance), **~2,850 tok/s** prefill on 12.3K-token needle recall, and verified executable code generation |

See [STARTSTOP.md](STARTSTOP.md) for native startup, shutdown, launcher parameters, and Ripple's condensed limits, and [occamy-conversion.md](occamy-conversion.md) for the Occamy implementation history. The native-host section near the end of this README covers the established 27B, Qwen4 FITQ, and Flash-Next launchers.

The sections below retain the upstream Saber overview and operating documentation, including the original container-based workflow.

## Upstream Saber overview

A high-performance Rust inference engine for **AMD Radeon AI PRO R9700 (`gfx1201` / RDNA4)** with native **FITQ** (preferred) and **EXL3 v2** support, pure **D-Flash 2** speculative decoding, up to **1M-token context**, optional vision, and an OpenAI-compatible API.

> **FITQ is our preferred quantization format.** Every Saber model family loads `.fitq` directly with **zero disk repack**, **zero base checkpoint**, SHA-256 verification on open, and native RDNA4 GPU trellis (`t2`–`t6`) + `plain8` W8A8 kernels.
>
> **Flagship Qwen4-35B-A3B Release (FITQ `v1.0.3` + D-Flash 2 `t6`):**
> - **Target:** [`Launch80/Qwen4-35B-A3B-FITQ`](https://huggingface.co/Launch80/Qwen4-35B-A3B-FITQ) (`32.7 GB` on disk · `20.22 GiB` GPU weights · `0.0147` KL · `95.92%` Top-1 / `99.92%` Top-5 vs BF16)
> - **Drafter:** [`Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6`](https://huggingface.co/Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6) (`469 MB` on disk · `0.437 GiB` GPU weights · anchored to target)

---

## Performance at a Glance

Measured on **2× Radeon AI PRO R9700** (`210 W/card` for latest Qwen4 FITQ TP=2 Wave 5 + Tier 1; `300 W/card` for prior Qwen4 FITQ TP=1 & 300 W TP=2 prefill; `210 W/card` for EXL3/27B, cold prefix cache, BetterBench `--quick`):

| Model & Format | Single-Stream Decode (`b=1`) | Concurrency (`c=8`) | Prefill (`8k` / `32k` / `64k`) | Context |
|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B · FITQ `v1.0.3` + D-Flash 2 `t6`** *(TP=2, preferred)* | **418.9–423.4 med / up to 599 tok/s** *(9.4 ms p50 / 10.4 ms p99 update)* | **998.5 agg tok/s** *(155.6/req · 136.5 ms TTFT p99)* | **17,161 / 16,494 / 15,763 tok/s** *(300 W: 18,734 / 18,264 / 17,119)* | 1,048,576 |
| **Qwen4-35B-A3B · FITQ `v1.0.3` + D-Flash 2 `t6`** *(1 GPU · TP=1)* | **316.9 med / up to 420 tok/s** *(12.8–13.4 ms update)* | **656.3 agg tok/s** *(102.2/req)* | **12,709 / 12,161 / 11,366 tok/s** | 1,048,576 |
| **Qwen4-35B-A3B · EXL3 v2** *(native, zero repack)* | **376–412 tok/s** *(10.6 ms update)* | **833.1 agg tok/s** | **13,465 / 13,424 / 12,826 tok/s** | 1,048,576 |
| **Qwen3.8-27B · MACaQ W4A8-NARI3 + D-Flash 2** *(TP=2 / TP=1)* | **229–237 tok/s** *(TTFT 38 ms)* | **644 agg tok/s** | **~5,200 tok/s** | 262,144 |
| **Inkling 2 Mini · NVFP4 + D-Flash 2** *(TP=2 / TP=1)* | Fast MoE *(22 GB self-contained)* | Multi-stream | High-throughput MXFP8/NVFP4 | Full |
| **Qwen3.8 Flash-Next · MACaQ** *(TP=2)* | MoE *(8-bit trunk + FP8 KV)* | Multi-stream | High-throughput | 262,144 |

**Qwen4-35B-A3B FITQ `v1.0.3` + D-Flash 2 `t6` — `TP=2` highlights (`210 W/card`, `SABER_ONE_PROC=1`, ragged batched prefill, `b=2` adaptive spec tree, pull zero-CU `ar_stream`, boot pre-capture, 36 s boot):**
- **Single-stream (`b=1`):** `418.9 tok/s` weighted median (`math 598.7`, `json 540.4`, `code 459.4`, `file_edit 416.3`, `summarization 404.6`, `reasoning 376.2` tok/s), **`9.4 ms` update p50 / `10.4 ms` update p99**, `41 ms` TTFT p50 *(greedy `b=1`: `json 614.8`, `math 635.6 tok/s`)*.
- **Concurrency sweep (`c=1 / 2 / 4 / 8`):** **`362.8 / 541.4 / 756.0 / 998.5 agg tok/s`** (`429.4 / 317.5 / 231.9 / 155.6` per-request median tok/s; TTFT p99 **`58.4 / 60.5 / 116.3 / 136.5 ms`** — `0` concurrency on-demand graph captures).
- **Prefill (`2k / 8k / 16k / 32k / 64k`):** **`12,662 / 17,161 / 16,892 / 16,494 / 15,763 tok/s`** at `210 W/card` (`2k` 1% low `12,503 tok/s`; at `300 W/card`: `13,395 / 18,734 / 18,265 / 18,264 / 17,119 tok/s`).

**Qwen4-35B-A3B FITQ `v1.0.3` + D-Flash 2 `t6` — 1-GPU `TP=1` highlights (single R9700 32 GB at `300 W`, 30 s boot):**
- **Single-stream (`b=1`):** `316.9 tok/s` weighted median (`json 420.0`, `math 389.9`, `code 346.9`, `file_edit 300.0`, `summarization 299.5`, `reasoning 297.2` tok/s), **`12.8–13.4 ms` update p50**, `52 ms` TTFT p50.
- **Concurrency sweep (`c=1 / 2 / 4 / 8`):** **`269.0 / 360.4 / 497.7 / 656.3 agg tok/s`** (`329.3 / 223.9 / 146.6 / 102.2` per-request median tok/s).
- **Prefill (`2k / 8k / 16k / 32k / 64k`):** **`9,826 / 12,709 / 12,433 / 12,161 / 11,366 tok/s`** *(99% high up to `12,923 tok/s` HTTP at 8k)*.

---

## Quick Start (Qwen4-35B-A3B FITQ in 3 Steps)

### Requirements

| Component | Requirement |
|---|---|
| **GPUs** | 1× or 2× AMD Radeon AI PRO R9700 (`gfx1201`) — `TP=2` default, `TP=1` single-card supported for Qwen4 FITQ, Qwen4 EXL3 v2, Qwen3.8-27B, and Inkling 2 Mini |
| **OS & Runtime** | Linux with ROCm kernel driver (`/dev/kfd`, `/dev/dri`) and **Podman or Docker** |
| **Storage** | Fast NVMe (`/mnt/nvme` by default, override with `SABER_NVME`) — `~34 GB` for Qwen4 FITQ + drafter |
| **Permissions** | User in `video` and `render` groups (`sudo usermod -aG video,render $USER`, then re-login) |

All builds and GPU runs execute inside the dev container — no host ROCm toolchain required.

### 1. Clone and Build the Container Image (One-Time)

```bash
git clone https://github.com/GGZ14/saber-engine.git && cd saber-engine
tools/build-image.sh
```

### 2. Download Qwen4-35B-A3B FITQ + D-Flash 2 Drafter

Requires the Hugging Face CLI (`pip install -U 'huggingface_hub[cli]'`). Downloads are resumable and need no login:

```bash
tools/fetch_packs.sh qwen4
```

This downloads [`Launch80/Qwen4-35B-A3B-FITQ`](https://huggingface.co/Launch80/Qwen4-35B-A3B-FITQ) and [`Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6`](https://huggingface.co/Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6) into `/mnt/nvme/models/fitq-qwen4/` (or `$SABER_NVME/models/fitq-qwen4/`).

### 3. Serve and Send a Request

```bash
# Builds the release binary on first run, boots both GPUs (TP=2), and waits for /v1/models on :8080
tools/serve_qwen4.sh

# Single-GPU (TP=1) on one 32 GB R9700:
tools/serve_qwen4.sh --tp 1

# On subsequent boots, skip the Rust build:
tools/serve_qwen4.sh --no-build
tools/serve_qwen4.sh --tp 1 --no-build
```

Test the OpenAI-compatible API:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-FITQ",
    "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
    "max_tokens": 128
  }'
```

The server exposes `/v1/models`, `/v1/chat/completions`, `/v1/completions`, and `/metrics`. Stop it anytime with `tools/serve_qwen4.sh stop`.

---

## Copy Our FITQ `v1.0.3` + D-Flash 2 Recipe

Want to reproduce our [`Launch80/Qwen4-35B-A3B-FITQ`](https://huggingface.co/Launch80/Qwen4-35B-A3B-FITQ) target and [`Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6`](https://huggingface.co/Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6) drafter (or apply the same recipe to another checkpoint)?

Built with [**FITQ**](https://github.com/Morrowmake/fitq) `v1.0.3`:

```bash
# 1. Quantize the Qwen4-35B-A3B target
#    Sensitivity-guided mixed t4/t6 routed experts, plain8 trunk/head/shared, int8 vision, TP=2 safe
FITQ_EXPERT_WIDTHS=4,t6 \
FITQ_ATTN_WIDTHS=8 \
FITQ_HEAD_WIDTHS=8 \
FITQ_SHARED_WIDTHS=8 \
python3 -m fitq quantize \
  --model Qwen/Qwen4-35B-A3B \
  --out ./Qwen4-35B-A3B-FITQ \
  --bpw 4.8 \
  --tp-safe 2 \
  --vision int8 \
  --mtp omit \
  --table t4 \
  --quality max \
  --moe-router-power 2 \
  --gpus 0,1

python3 -m fitq verify ./Qwen4-35B-A3B-FITQ

# 2. Quantize and anchor the D-Flash 2 t6 speculative drafter
python3 -m fitq drafter \
  --model incoai/Qwen4-35B-A3B-DFlash2 \
  --target ./Qwen4-35B-A3B-FITQ \
  --out ./Qwen4-35B-A3B-DFlash2-FITQ-t6 \
  --linear t6 \
  --rot-in-max 128 \
  --linear-re '(^|\.)(fc|(q|k|v|o|gate|up|down)_proj)\.weight$' \
  --device cuda

python3 -m fitq verify ./Qwen4-35B-A3B-DFlash2-FITQ-t6
```

### Measured Target Quality (`fitq eval --activation a8 --sim-tp 2`, 36 held-out docs / 39,521 tokens)

| Metric | FITQ `v1.0.3` (`Launch80/Qwen4-35B-A3B-FITQ`) |
|---|---:|
| **Pooled / Macro / Domain-Macro KL vs BF16** | **`0.01471`** / **`0.01332`** / **`0.01354`** |
| **Top-1 / Top-5 Match vs BF16** | **`95.92%`** / **`99.92%`** |
| **Perplexity** (`BF16 → quant`) | `2.8985 → 2.9027` (`+0.15%`) |
| **Storage / GPU Footprint** | `32.74 GB` on disk · **`20.22 GiB`** text GPU weights |

---

## Supported Formats & Models

### 1. Native FITQ (Preferred — Zero Repack)

Any `.fitq` file or directory works out of the box via the unified launcher `tools/serve.sh` or model-specific launchers. See [`docs/FITQ-GUIDE.md`](docs/FITQ-GUIDE.md) for the full architecture and options.

```bash
# Auto-detects Qwen4 MoE, Dense 27B, or Inkling 2 from .fitq and finds sibling D-Flash 2 drafters
tools/serve.sh --model /path/to/model-fitq-dir --drafter /path/to/drafter-fitq-dir
```

### 2. Native EXL3 v2 (Zero Repack — TP=2 & TP=1)

Saber Engine also runs **EXL3 v2** `Qwen4-35B-A3B` checkpoints natively on RDNA4 (`gfx1201`) in both **TP=2** (2 GPUs) and **TP=1** (single 32 GB R9700) with custom `exl3` DPP16 kernels, resident PLE, and D-Flash 2 speculative decoding — just point `PACK` at the EXL3 directory:

```bash
# Dual-GPU (TP=2):
PACK=/path/to/Qwen4-35B-A3B-EXL3-v2-24GB tools/serve_qwen4.sh --no-build

# Single-GPU (TP=1):
PACK=/path/to/Qwen4-35B-A3B-EXL3-v2-24GB tools/serve_qwen4.sh --tp 1 --no-build
```

### 3. All Published Models & Launchers

| Model | Format & Weights | Download | Serve |
|---|---|---|---|
| **Qwen4-35B-A3B** *(flagship)* | FITQ `v1.0.3` ([`Launch80/Qwen4-35B-A3B-FITQ`](https://huggingface.co/Launch80/Qwen4-35B-A3B-FITQ)) + D-Flash 2 `t6` ([`Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6`](https://huggingface.co/Launch80/Qwen4-35B-A3B-DFlash2-FITQ-t6)) · `33.2 GB` | `tools/fetch_packs.sh qwen4` | `tools/serve_qwen4.sh` |
| **Qwen3.8-27B** *(TP=2 / TP=1)* | MACaQ W4A8-NARI3 ([`Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER)) + D-Flash 2 · `28 GB` | `tools/fetch_packs.sh 27b-macaq-w4a8-nari3` *(or `-tp1`)* | `tools/serve_27b.sh` *(or `--tp 1`)* |
| **Inkling 2 Mini** *(TP=2 / TP=1)* | NVFP4 ([`Launch80/Inkling-2-Mini-NVFP4-SABER`](https://huggingface.co/Launch80/Inkling-2-Mini-NVFP4-SABER)) + D-Flash 2 · `22 GB` | `tools/fetch_packs.sh inkling` | `tools/serve_inkling.sh` |
| **Qwen3.8 Flash-Next** *(TP=2)* | MACaQ MoE ([`Launch80/Qwen3.8-Flash-Next-MACaQ-SABER`](https://huggingface.co/Launch80/Qwen3.8-Flash-Next-MACaQ-SABER)) · `211 GB` | `tools/fetch_packs.sh flashnext` | `tools/serve_flashnext.sh` |

---

## Browser Console, Setup Wizard & Model Registry

- **Browser Console (`saber ui`):** Live throughput/latency dashboard, setup wizard, usage history, and per-label API keys on `http://127.0.0.1:8090/`. Full docs in [`docs/CONSOLE.md`](docs/CONSOLE.md).
  ```bash
  tools/serve_console.sh            # launch web UI on :8090
  tools/serve_console.sh --mock     # preview without GPUs
  ```
- **Guided Terminal Wizard:** Interactive Python TUI (stdlib only) to verify GPUs, pull weights, configure flags, and start/stop the server:
  ```bash
  tools/saber-setup
  ```
- **Model Registry CLI (`saber models`):** List, pull, inspect, and serve registered 27B packs (see [`docs/MODELS.md`](docs/MODELS.md)):
  ```bash
  saber models                      # list published models
  saber models pull nari3           # pull target + drafter (sha256-verified)
  saber serve --model nari3         # serve on :8080
  ```

---

## Common Options & Day-to-Day Usage

### Podman or Docker

Every script in `tools/` uses **Podman** when installed and falls back to **Docker** automatically. Override with `SABER_CONTAINER=docker` (or `podman`). SELinux hosts are handled automatically (`--security-opt label=disable`).

### Key Environment Variables & Flags

| Setting | Default | Description |
|---|---|---|
| `PORT` | `8080` | HTTP listen port |
| `SABER_NVME` | `/mnt/nvme` | Storage root containing `models/`, `saber-packs/`, and `saber-kv/` |
| `PACK` | auto-detected | Path to a `.fitq` file/dir, EXL3 dir, or Saber pack (`serve_qwen4.sh`) |
| `FN_DRAFT_PACK` | auto-detected | Path to a `.fitq` or packed D-Flash 2 drafter (`FN_SPEC=off` disables speculation) |
| `MAX_CTX` | `1048576` *(Qwen4)* / `262144` *(27B)* | Max context length |
| `SABER_P2P_MODE` | `sdma` | Qwen4 TP2 uses lossless BF16 pulls on eligible large eager prefills and exact reductions elsewhere. Set `exact` to force one-shot reductions. `band` allows lossy WHT6. See [GPU peer transport](docs/GPU-P2P-REVIEW.md). |
| `SABER_ONE_PROC` | `1` | Single-process dual-GPU `TP=2` (direct UVA P2P, shared FITQ/EXL3 container & embeddings, faster boot & lower step latency; supported across Qwen4, 27B, and Inkling; set `0` for legacy two-process mode) |
| `SABER_PF_HC_SP` | `1` | Sequence-parallel Hyper-Connections on `TP=2` prefill (`m >= 512`, bit-exact; cuts HC prefill latency nearly in half; set `0` to disable) |
| `--no-build` | off | Reuse the existing release binary instead of rebuilding |
| `--fn-hc-backend` | `auto` | Select Qwen4 FITQ [hyperconnection mixers](docs/QWEN4-HC.md). Use `bf16` to avoid HC8 requantization, `native` for compact FITQ storage, or `hc8` for speed. |
| `--fn-gdn-state-f32` | off | Use FP32 recurrent state and verification snapshots. See [Qwen4 GDN precision and benchmarks](docs/QWEN4-GDN.md). |
| `--fn-thinking off` | `on` | Disable default thinking mode on Qwen4 / Flash-Next |
| `--fn-vision lazy\|on\|off` | `lazy` | Enable/disable image input (`--vision lazy\|on\|off` for 27B) |
| `stop` | — | Stop the running server container (e.g. `tools/serve_qwen4.sh stop`) |

### Multimodal (Images)

Pass OpenAI-style `image_url` data URIs to `/v1/chat/completions` when vision is enabled (`--fn-vision lazy` on Qwen4/Flash-Next or `--vision lazy` on 27B):

```bash
IMG=$(base64 -w0 photo.jpg)
curl -s http://localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-FITQ",
    "messages": [{"role": "user", "content": [
      {"type": "text", "text": "What is in this picture?"},
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}}
    ]}],
    "max_tokens": 200
  }'
```

### Troubleshooting

| Symptom | Fix |
|---|---|
| `permission denied` on `/dev/kfd` or `/dev/dri/renderD*` | Run `sudo usermod -aG video,render $USER` and log in again. |
| `port 8080 is already in use` | Stop the running server (`tools/serve_qwen4.sh stop`) or pass `PORT=8100`. |
| `no pack, .fitq, or EXL3 dir at ...` | Run `tools/fetch_packs.sh qwen4` or set `PACK=/path/to/model`. |
| Container logs | `podman logs -f saber-qwen4-serve` (or `docker logs -f ...`). |
| Exit code `86` | A rank hit a fatal error — check the last line of container logs (`saber: FATAL rank R: ...`). |

---

## Optional: NVMe-to-VRAM P2P (`amdgpu.p2pmem_mb`)

`tools/kernel/fn71/` includes an optional Linux kernel patch (`CONFIG_PCI_P2PDMA`) that registers a PCI P2PDMA VRAM pool (`amdgpu.p2pmem_mb=2048`) so NVMe loads stream directly to GPU VRAM at ~10 GB/s without touching host memory bandwidth. Saber automatically uses P2P when present and falls back cleanly to host RAM otherwise.

---

## Native host builds

This fork also has direct host launchers; they do not use Docker or Podman. They need Rust, a ROCm 7.x runtime (default `/opt/rocm`, override with `ROCM_PATH`), and the shipped `prebuilt/gfx1201` code objects.

```bash
cargo build --release -p saber-cli
./target/release/saber --help

tools/fetch_packs.sh qwen4                   # 33.2 GB: Qwen4-35B-A3B FITQ v1.0.3 + D-Flash 2 t6
tools/serve_qwen4_native.sh --no-build       # Qwen4 FITQ TP=2 (or TP=1 for 1-GPU)

tools/fetch_packs.sh 27b-tp1                 # about 25 GB; use 27b for TP=2
tools/serve_27b_native.sh --tp 1 --no-build --enable-prefix-caching on
# Two cards: tools/serve_27b_native.sh --tp 2 --no-build

tools/fetch_packs.sh flashnext               # about 70 GB of packs + 170 GB checkpoint
tools/serve_flashnext_native.sh --no-build   # Flash-Next, TP=2 only

tools/fetch_packs.sh inkling                 # 20.73 GB, self-contained
tools/serve_inkling_native.sh --no-build     # Inkling 2 Mini, TP=2, text-only

tools/serve_daisyrose_native.sh --dflash --no-build   # DaisyRose-27B W4A8 + DFlash2, TP=2
OCCAMY_W4A8_PACK=/path/to/occamy-1.0-mxfp4-w4a8 \
  OCCAMY_MTP=/path/to/occamy-1.0-mtp-mxfp4-w4a8 SPEC_DEPTH=2 \
  tools/serve_occamy_native.sh --no-build    # Occamy 1.0 MXFP4 W4A8 + W4A8-MTP, TP=2
SABER_DENSE_FITQ=1 PACK=/path/to/dense-27b-fitq DRAFT= \
  tools/serve_27b_native.sh --tp 2 --no-build # Dense 27B FITQ native GPU decoder, TP=2
NEMOCHONK_MODEL=/path/to/nemochonk-nano-95b-fitq2 NEMOCHONK_DFLASH2=/path/to/nemochonk-nano-95b-dflash2 \
  tools/serve_nemochonk_native.sh --no-build  # NemoChonk-Nano-95B FITQ EP=2/TP=2 (uses target/release/nemochonk-serve)
```

The native launchers build by default when `--no-build` is absent, accept the same engine options and environment defaults as their container counterparts, and run in the foreground (stop with Ctrl-C). For 27B/Qwen4 TP=1, select the card with `DEVICE=0` / `GPU=0`; for TP=2, use `HIP_DEVICES=0,1`. Flash-Next and Qwen4 FITQ use `SABER_NVME` as the parent of `models/`, `saber-packs/`, and `saber-kv/`; on this checkout it is `/srv/models/saber-models`.

---

## Development & Repository Layout

```bash
tools/dev.sh cargo test --workspace                    # run Rust tests in dev image
tools/dev.sh cargo build --release -p saber-cli        # build release binary
tools/hipcc.sh crates/saber-kernels/hip/<k>.hip out.hsaco
cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings
```

| Path | Description |
|---|---|
| `crates/saber-cli` | `saber` binary (`serve`, `engine`, `models`, `ui`, `probe`, `gate`) |
| `crates/saber-engine`, `-exec`, `-plan`, `-sched` | Core inference engine, execution graphs, launch planner, scheduler |
| `crates/saber-kernels`, `prebuilt/gfx1201` | HIP kernel sources and compiled `gfx1201` code objects + manifests |
| `crates/saber-mem`, `-model` | Native FITQ, EXL3 v2, and pack readers + model definitions |
| `crates/saber-serve`, `crates/saber-console`, `ui/` | OpenAI HTTP server and browser console SPA |
| `tools/` | Launchers, `fetch_packs.sh`, `saber-setup`, kernel generators, verification tools |
| `docs/` | [`FITQ-GUIDE.md`](docs/FITQ-GUIDE.md), [`FITQ-PROFILE.md`](docs/FITQ-PROFILE.md), [`CONSOLE.md`](docs/CONSOLE.md), [`MODELS.md`](docs/MODELS.md) |

---

## License

Saber Engine is licensed under the [**Apache License 2.0**](LICENSE) (Copyright 2026 GGZ14). If you redistribute it or a fork, keep [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) intact.

Exceptions: `tools/kernel/fn71/` contains a Linux kernel patch under GPL-2.0, and downloaded model weights retain their respective upstream licenses.
