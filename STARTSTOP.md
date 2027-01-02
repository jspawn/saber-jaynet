# Native Saber: start, stop, and JayNet connection

This guide covers the host-native launchers in `/srv/saber-jaynet-dev`:

| Configuration | Model ID | GPUs | Default context | Startup command |
|---|---|---|---|---|
| Qwen4-35B-A3B FITQ (TP2 / TP1) | `qwen4-35b-a3b` / `qwen4` | GPUs 0+1 or 1 card | 1,048,576 *(FITQ)* / 262,144 *(legacy)* | `tools/serve_qwen4_native.sh` *(or `--tp 1`)* |
| NemoChonk-Nano-95B FITQ EP=2/TP=2 | `NemoChonk-Nano-95B-A7B-Preview` | GPUs 0 and 1 | 131,072 | `tools/serve_nemochonk_native.sh` |
| Dense 27B FITQ TP2 (target-only) | `Qwen3.8` *(override `MODEL`)* | GPUs 0 and 1 | 262,144 | `SABER_DENSE_FITQ=1 PACK=... DRAFT= tools/serve_27b_native.sh --tp 2` |
| Qwen3.8-27B TP1 | `Qwen3.8` | GPU 0 | 65,536 | `tools/serve_27b_native.sh --tp 1` |
| Qwen3.8 Flash-Next TP2 | `Qwen3.8-Flash-Next` | GPUs 0 and 1 | 262,144 | `tools/serve_flashnext_native.sh` |
| Inkling 2 Mini TP2 | `Inkling-2-Mini` | GPUs 0 and 1 | 262,144 | `tools/serve_inkling_native.sh` |
| DaisyRose-27B TP2 | `DaisyRose-27B` | GPUs 0 and 1 | 262,144 | `tools/serve_daisyrose_native.sh --dflash` |
| Occamy 1.0 TP2 (W4A8 + MTP) | `occamy-1.0` / `occamy` | GPUs 0 and 1 | 262,144 | `tools/serve_occamy_native.sh` |
| Kolibri-1 TP2 | `Kolibri-1` | GPUs 0 and 1 | 262,144 | `tools/kolibri_serve_native.sh` |
| Ripple-65B Preview TP2 | `Ripple-65B-Preview` / `ripple` | GPUs 0 and 1 | 131,072 | `tools/ripple_serve_native.sh` |

The 27B, Flash-Next, and Inkling servers:

- run directly on the host, without Docker or Podman;
- run in the foreground and stop cleanly on SIGINT (`Ctrl-C`);
- listen on `127.0.0.1:8080` by default (`HOST=0.0.0.0` only for deliberate LAN serving);
- expose OpenAI-compatible HTTP endpoints without authentication;
- use the GPUs, so only one model server should run at a time.

Do not expose the port to an untrusted network. For local JayNet integration, connect through loopback.

## JayNet connection settings

Use these values after the selected server reports ready:

| Setting | 27B TP1 | Flash-Next TP2 |
|---|---|---|
| OpenAI base URL | `http://127.0.0.1:8080/v1` | `http://127.0.0.1:8080/v1` |
| Model | `Qwen3.8` | `Qwen3.8-Flash-Next` |
| API key | Not required | Not required |
| Chat endpoint | `POST /v1/chat/completions` | `POST /v1/chat/completions` |
| Text completion endpoint | `POST /v1/completions` | `POST /v1/completions` |
| Readiness endpoint | `GET /v1/models` | `GET /v1/models` |
| Health/metrics | `GET /health`, `GET /metrics` | `GET /health`, `GET /metrics` |

The request's `model` value must match the served model ID. Streaming is supported with `"stream": true`.

## Before every start

```bash
cd /srv/saber-jaynet-dev
/opt/rocm/bin/rocm-smi --showpids
```

Confirm that every required GPU is free. Do not stop JayNet or another GPU workload automatically; free the cards first. Also check that no old server owns the port:

```bash
ss -ltnp | grep ':8080'
```

The launchers check for a listening port and for the legacy `qwen_prod_nvfp4` user service, but they do not otherwise reserve GPUs.

## Qwen3.8-27B TP1

### Start

The verified single-GPU command is:

```bash
cd /srv/saber-jaynet-dev
SABER_PACKS=/srv/models/saber-models/saber-packs DEVICE=0 \
  tools/serve_27b_native.sh --tp 1 --no-build --enable-prefix-caching on
```

Use GPU 1 instead with `DEVICE=1`. `DEVICE` selects one physical HIP device; do not set `HIP_DEVICES` for TP1.

Omit `--no-build` when the release binary needs to be rebuilt. Building is the default and does not require a GPU:

```bash
SABER_PACKS=/srv/models/saber-models/saber-packs DEVICE=0 \
  tools/serve_27b_native.sh --tp 1 --enable-prefix-caching on
```

### Ready check

In another terminal:

```bash
curl -fsS http://127.0.0.1:8080/v1/models
```

Wait for a successful JSON response containing `Qwen3.8` before sending JayNet traffic.

### Optional 27B TP2 mode

The launcher supports TP2, but this mode has not been verified in this checkout. It needs the separate TP2 packs from `tools/fetch_packs.sh 27b` and both GPUs:

```bash
SABER_PACKS=/srv/models/saber-models/saber-packs HIP_DEVICES=0,1 \
  tools/serve_27b_native.sh --tp 2 --no-build --enable-prefix-caching on
```

TP2 defaults to 262,144 context tokens and 8 concurrent sequences. The TP1 and TP2 packs are not interchangeable.

## Qwen3.8 Flash-Next TP2

### Start

The verified two-GPU command is:

```bash
cd /srv/saber-jaynet-dev
SABER_NVME=/srv/models/saber-models HIP_DEVICES=0,1 \
  tools/serve_flashnext_native.sh --no-build
```

`SABER_NVME=/srv/models/saber-models` is required for the current asset layout. It makes the launcher use:

- packs under `/srv/models/saber-models/saber-packs/`;
- KV and prompt-cache data under `/srv/models/saber-models/saber-kv/`;
- output under `.cache/serve-flashnext/run/` in the repository.

The checkpoint is at `/srv/models/saber-models/models/Qwen3.8-Flash-Next-Quark-MXFP4`. Its absolute path is recorded in the pack's `manifest.json` and `ple/ple_index.json`. An online refetch can restore the hosted `/mnt/nvme/...` paths; do not refetch as part of routine startup.

Omit `--no-build` to rebuild before starting. Flash-Next is TP2-only in this launcher.

### Ready check

```bash
curl -fsS http://127.0.0.1:8080/v1/models
```

Wait for a successful JSON response containing `Qwen3.8-Flash-Next`.

## Inkling 2 Mini TP2

### Start

The validated two-GPU JayNet configuration uses one sequence and 262,144 context tokens:

```bash
cd /srv/saber-jaynet-dev
SABER_NVME=/srv/models/saber-models HIP_DEVICES=0,1 \
  tools/serve_inkling_native.sh --no-build
```

The pack is self-contained under `/srv/models/saber-models/saber-packs/inkling-2-mini-nvfp4`, including its dense base, tokenizer, chat template, int8 trunk, experts, and drafter. Fetch or resume it with:

```bash
SABER_NVME=/srv/models/saber-models tools/fetch_packs.sh inkling
```

The server is text-only (no vision) and its Inkling parser exposes `reasoning`, visible content, and OpenAI tool calls, including streaming and tool-result history. `reasoning_effort` accepts `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, and `max`. `MODEL=Inkling-2-Mini` is the default served ID; JayNet's preset overrides it with its configured alias. The checkpoint advertises 1,048,576 context tokens, but this is not a validated serving limit. Allocation passed at 32K, 64K, 128K, and 256K. Real requests with 40,047 prompt tokens passed at 64K, 90,047 at 128K, and 140,047 at 256K, including correct early-code recall. At 256K with the drafter and one sequence, rank 0 used 25.54 GiB and rank 1 used 18.61 GiB. Larger contexts and multiple sequences remain unvalidated.

### Ready check

```bash
curl -fsS http://127.0.0.1:8080/v1/models
```

Wait for a successful JSON response containing the configured model ID. Stop through the same foreground/process-group procedure as Flash-Next.

## DaisyRose-27B TP2

The default remains the existing MXFP4 pack. The locally calibrated MACaQ
W4A8-iu8 experiment lives beside it and does not overwrite the rollback:

```bash
cd /srv/saber-jaynet-dev
DAISY_PACK=/srv/models/saber-models/saber-packs/daisyrose-27b-macaq-w4a8-tp2-bf16head \
  tools/serve_daisyrose_native.sh --no-build
```

This is target-only, one sequence, 262,144 context. For DFlash2, `--dflash`
also defaults to 262,144 context with `SPEC_TREE=ancestor9` (greedy and
sampled tree verification), `DRAFTER_STORE=deferred`, `SABER_IU8_KS_TARGET=32`,
and bit-exact P27-1d split prefill AllReduce overlap (~18.8 GiB/rank KV
headroom after the 1.09 GiB TP2 IPC `ar_scratch` reclamation):

```bash
DAISY_PACK=/srv/models/saber-models/saber-packs/daisyrose-27b-macaq-w4a8-tp2-bf16head \
  tools/serve_daisyrose_native.sh --no-build --dflash
```

Set `SPEC_TREE=off SPEC_TREE_SAMPLED=off` to fall back to chain-of-7
verification. The MXFP4 rollback needs only
`DAISY_PACK=/srv/models/saber-models/saber-packs/daisyrose-27b-mxfp4-tp2-bf16head`.
Use `DAISY_DRAFT` to override its companion pack. Readiness and shutdown follow
the same `/v1/models` and process-group procedure as the other native servers.

W4A8 validation on 2026-11-28 covered real TP2 boot, coherent basic and streamed
output, separated reasoning, automatic tool calls and tool-result history, clean
OpenAI errors, and coordinated GPU-releasing shutdown. A three-turn cache probe
reported `cached_tokens` 0, 2592 and 2624. Target-only and DFlash produced
byte-identical greedy text under both W4A8 and MXFP4. The calibrated PyTorch
reference and BF16 chose the same first token; its one-prompt top-5 KL was
0.010768, which is a diagnostic, not a full quality result.

On one fixed 256-token counting workload (two runs per boot, one sequence,
temperature 0), the mean rates were:

| Target | Target-only | FP8 DFlash2 |
|---|---:|---:|
| MXFP4 | 57.44 tok/s | 270.20 tok/s |
| MACaQ W4A8-iu8 | 59.63 tok/s | 276.82 tok/s |

The full quality run used the W4A8 target with FP8 DFlash2 at 131,072 context.
GSM8K completed all 1,319 test cases with the standard 8-shot chain-of-thought
prompt, greedy sampling, `xhigh` reasoning and no explicit token cap: 1,286 were
correct (97.50%), with no length finishes or missing answer extractions. Six
needle probes at exactly 32,768 and 120,000 prompt tokens, with unique codes near
10%, 50% and 90% depth, all returned the exact code. Their WikiText2 test-split
filler was disjoint from the train-split calibration data. This is not an exact
reproduction of upstream's unpublished eval harness. Raw responses and summaries
are under `target/macaq-daisyrose-27b/quality/results/`; the server exited cleanly
on process-group SIGINT and released both GPUs.

Forced single-function `tool_choice`, stop-string aborts, DFlash EOS counting,
and incremental streaming tool-argument parsing were subsequently fixed, and
dual-cut leading-system (`CutKind::Sys`) plus conversation-boundary prefix
snapshots were added to `saber-sched`.

### DaisyRose parameters

| Parameter | Default | Meaning |
|---|---|---|
| `DAISY_PACK` | `/srv/models/saber-models/saber-packs/daisyrose-27b-mxfp4-tp2-bf16head` | Target pack directory |
| `DAISY_DRAFT` | `/srv/models/saber-models/saber-packs/daisyrose-27b-dflash2-tp2-bf16head` | Optional DFlash2 pack |
| `DAISY_CHECKPOINT` | `$DAISY_PACK` (self-contained) | Tokenizer/config source (defaults to `$DAISY_PACK` when present) |
| `MAX_CTX` | `262144` (target-only and `--dflash`) | Tokens per sequence |
| `MAX_SEQS` | `1` | Concurrent requests |
| `SPEC_TREE` / `SPEC_TREE_SAMPLED` | `ancestor9` / `on` (`--dflash`) | Tree verification (`off` = chain-of-7) |
| `DRAFTER_STORE` | `deferred` (`--dflash`) | Last-chunk drafter context store |
| `SABER_IU8_KS_TARGET` | `32` | W4A8-iu8 decode split-K block target |
| `PREFILL_AR_OVERLAP` / `AR_FORM` | `1024` / `split` | Bit-exact P27-1d split prefill AllReduce overlap |
| `--dflash` | Off | Enable the DFlash2 drafter companion |
| `SERVED_NAME` | `DaisyRose-27B` | Served model ID |

## Engine failure behavior

On the 27B-family native executor, including DaisyRose, an engine thread that stops answering is a fatal serving-tier failure, not a per-request retry condition. Saber closes the listener, fails in-flight and queued requests with 503, and exits with code 86 within the fatal-watchdog bound so the supervisor can restart the whole TP tier. A failed non-final prefill chunk is aborted without advancing its prompt position or saving prefix-cache state.

For servers using the shared OpenAI plane, an empty non-streaming engine abort returns an OpenAI error with HTTP 500 (or 503 after a fatal) on both `/v1/chat/completions` and `/v1/completions`; it no longer returns a successful response with `finish_reason: "abort"` and zero completion tokens.

## Stop

### Foreground terminal

Press `Ctrl-C` once and wait for the process to exit. This sends SIGINT to the server and its TP worker. Do not close the terminal or kill only one TP rank as the normal stop method.

Confirm that the listener and GPU processes are gone:

```bash
ss -ltnp | grep ':8080' || true
/opt/rocm/bin/rocm-smi --showpids
```

Stopping the server does not require deleting `saber-kv`; its files are persistent cache data, not a lock.

### Background or service-manager operation

The scripts do not daemonize and have no `stop` argument. JayNet or a service manager should:

1. Start the selected foreground command as a child in a new process group/session.
2. Save the leader PID/PGID and keep stdout/stderr in a log.
3. Poll `GET /v1/models` until it succeeds; process existence alone does not mean model readiness.
4. On stop, send SIGINT to the whole process group and wait for exit.
5. Escalate to SIGTERM only after a graceful-shutdown timeout, then check `rocm-smi --showpids`.
6. Do not use a broad `pkill -f saber`, which could stop an unrelated server.

Example for a manually managed background server:

```bash
cd /srv/saber-jaynet-dev
setsid env SABER_NVME=/srv/models/saber-models HIP_DEVICES=0,1 \
  tools/serve_flashnext_native.sh --no-build \
  >/srv/saber-fork/flashnext.log 2>&1 &
echo $! >/srv/saber-fork/flashnext.pid
```

Inspect the saved process before stopping it:

```bash
pid=$(cat /srv/saber-fork/flashnext.pid)
ps -o pid,pgid,cmd -p "$pid"
kill -INT -- "-$pid"
```

Wait for that PID to exit before removing the PID file or starting another model. The same process-group pattern works for 27B; use a separate log and PID file for each configuration.

## Launcher parameters

The native launchers process their own options first and pass all remaining arguments to the underlying `saber` command. Their `--help` output is the short reference:

```bash
tools/serve_27b_native.sh --help
tools/serve_flashnext_native.sh --help
tools/serve_inkling_native.sh --help
```

### Common parameters

| Parameter | Default | Meaning |
|---|---|---|
| `--no-build` | Build enabled | Reuse `target/release/saber`; recommended for normal restarts |
| `HOST` | `127.0.0.1` | HTTP bind address; use `0.0.0.0` only deliberately |
| `PORT` | `8080` | HTTP listen port |
| `ROCM_PATH` | `/opt/rocm` | ROCm installation |
| `SABER_BIN` | `$SABER_REPO/target/release/saber` | Alternate Saber executable |
| `SABER_REPO` | Repository containing `tools/` | Source/build tree |
| `PREBUILT` | `$SABER_REPO/prebuilt/gfx1201` | Shipped GPU code objects and manifests |
| `HIP_LIB` | `$ROCM_PATH/lib/libamdhip64.so.7` | HIP runtime library |
| `HSA_LIB` | `$ROCM_PATH/lib/libhsa-runtime64.so.1` | HSA runtime library; checked at startup |
| `GPU_MAX_HW_QUEUES` | `3` | ROCm hardware queues per process |
| `--help`, `-h` | — | Print launcher usage without starting |

### 27B parameters

| Parameter | Default | Meaning |
|---|---|---|
| `--tp 1` / `--tp 2` | `TP`, otherwise `2` | Tensor-parallel degree and corresponding pack layout |
| `DEVICE` | `0` | TP1 only: one physical HIP device index |
| `HIP_DEVICES` | `0,1` | TP2 only: exactly two physical HIP device indices |
| `SABER_PACKS` | `/mnt/nvme/saber-packs` | Pack directory; set to `/srv/models/saber-models/saber-packs` here |
| `MAX_CTX` | `65536` TP1; `262144` TP2 | Maximum tokens per sequence |
| `MAX_SEQS` | `4` TP1; `8` TP2 | Concurrent sequences |
| `BATCHES` | `1,2,4` TP1; `1,2,3,4,8` TP2 | Captured decode batch sizes |
| `WIDTHS` | `1,8` | Speculative verify widths |
| `DRAFT_BLOCK` | `8` | DFlash2 draft block size |
| `BUDGET_MIB` | `30500` | Per-rank device-buffer budget in MiB |
| `MODEL` | `Qwen3.8` | Served model ID |
| `TIER`, `DRAFT` | Selected by TP mode | Advanced pack-directory overrides |
| `TOKENIZER` | `.cache/template_corpus.tokenizer.json` | Tokenizer file |
| `CHAT_TEMPLATE` | `.cache/template_corpus.jinja` | Chat template |

Useful pass-through serving options:

| Option | Meaning |
|---|---|
| `--enable-prefix-caching on` | Reuse cached prefixes across compatible requests; off by default |
| `--prefix-cache-host-mib N` | Host memory for prefix snapshots per rank; default `6144` MiB |
| `--warm-prompts FILE` | Warm common system prompts at startup and enable prefix caching |
| `--vision off\|lazy\|on` | Text-only, on-demand vision, or resident vision; default `off` |
| `--tool-call-parser qwen3_coder` | Tool-call parser; this is the default |
| `--reasoning-parser qwen3` | Reasoning parser; this is the default |
| `--no-enable-auto-tool-choice` | Disable automatic tool-call parsing |
| `--verbose` | Debug logging |

All underlying options, including diagnostics and experimental controls, are listed by:

```bash
target/release/saber serve --help
```

### Flash-Next parameters

| Parameter | Default | Meaning |
|---|---|---|
| `--record-routes` | Off | Record served expert routes under `$SABER_NVME/saber-kv/routes/<date>/` |
| `SABER_RECORD_ROUTES` | `0` | Environment equivalent of `--record-routes` |
| `SABER_NVME` | `/mnt/nvme` | Parent of `saber-packs/` and `saber-kv/`; use `/srv/models/saber-models` here |
| `SABER_SHARED` | `$SABER_REPO/.cache` | Shared scratch directory |
| `PACK` | Auto-selected trunk8 pack under `$SABER_NVME/saber-packs/` | Weight-pack directory |
| `FN_TRUNK` | `w8-hc8-head` | Dense-trunk weight form |
| `FN_KV` | `fp8` | QSA KV dtype; `bf16` is the alternative |
| `FN_KV_DIR` | `$SABER_NVME/saber-kv` | KV slab and prompt-cache directory |
| `FN_ELASTIC_KV_MAX` | `0.5` | Extra elastic KV VRAM per rank in GiB |
| `FN_EXPERTS` | `tp2` | Expert layout; `ep` is the alternative |
| `FN_AGENT_DEFAULTS` | `1` | Enable agent-load tuning; set `0` to omit its flags |
| `FN_PREFIX_TREE_CUTS` | `asst` | Assistant-boundary prefix-tree cut rule (isolated in drive-cache keys via `pcache_tree_tag`) |
| `CHAT_TEMPLATE` | `$SABER_REPO/tools/templates/daisyrose_trailing_system.jinja` | Trailing-system template passed as `--fn-chat-template` |
| `FN_OUT` | `$SABER_SHARED/serve-flashnext/run` | Engine result/output directory |
| `FN_LOOP_ADAPTER` | Unset | Optional Looped-Qwen3.8-Flash-Next adapter `ckpt_final.safetensors` (`--fn-loop-adapter`) |
| `FN_LOOP_PASSES` | `2` (when adapter set) | Recurrent loop pass count `T >= 2` (`--fn-loop-passes`) |
| `FN_LOOP_CD_OMEGA` | `0.0` | Optional contrastive-decoding weight across loop passes (`--fn-loop-cd-omega`) |
| `HIP_DEVICES` | `0,1` | Exactly two physical HIP device indices |
| `HOST` | `127.0.0.1` | HTTP bind address passed as `--fn-host` |
| `MODEL` | `Qwen3.8-Flash-Next` | Served model ID passed as `--fn-served-name` |

`serve_flashnext_native.sh` raises `ulimit -Sn 65536` automatically so 131-shard
checkpoints do not hit `EMFILE` (`os error 24`), and prefix-cache hits are
reported in `usage.prompt_tokens_details.cached_tokens`. With
`FN_AGENT_DEFAULTS=1`, the launcher adds these unless explicitly overridden:

```text
--fn-kv-lazy 1024
--fn-prefix-tree-ram-gib 4.5
--fn-prefix-tree-cuts asst
--fn-prefill-yield 1
--fn-ring-idle
--fn-kv-admit-slab-tokens 338592
--spec-couple on
```

Useful pass-through serving options:

| Option | Default | Meaning |
|---|---|---|
| `--fn-max-ctx N` | `262144` in the verified agent-default boot | Maximum tokens per sequence |
| `--fn-served-name NAME` | `Qwen3.8-Flash-Next` | Served model ID |
| `--fn-thinking on\|off` | `on` | Default thinking behavior; requests can override it |
| `--fn-prefix-tree off` | On in the agent-default boot | Disable the tiered prefix tree |
| `--fn-vision off\|lazy\|on` | Lazy where supported | Vision mode; text-only is `off` |
| `--fn-loop-adapter FILE` | None | Load a `Looped-Qwen3.8-Flash-Next` recurrent-depth adapter (prefix tree and loop-aware FN43 ring are supported since `v0.14.1`) |
| `--fn-loop-passes T` | `2` | Number of recurrent passes through layers `16..31` when `--fn-loop-adapter` is set |
| `--fn-loop-cd-omega W` | `0.0` | Optional hidden-state contrastive-decoding scale between final and penultimate loop passes |
| `--fn-image-cache on\|off` | `on` | Content-hash image prompts in the prefix cache |
| `--fn-kv-ram-gib N` | Derived | Explicit pinned-RAM KV slab per rank; replaces lazy/admission-slab defaults |
| `--fn-kv-pcache-gib N` | `16` with prefix tree | Drive prompt-cache size per rank in GiB |
| `--warm-prompts FILE` | None | Warm common system prompts at startup |
| `--verbose` | Off | Debug logging |

All underlying options, including diagnostics and experimental controls, are listed by:

```bash
target/release/saber engine --help
```

### Inkling 2 Mini parameters

| Parameter | Default | Meaning |
|---|---|---|
| `SABER_NVME` | `/mnt/nvme` | Parent of `saber-packs/`; use `/srv/models/saber-models` here |
| `INK_PACK` | `$SABER_NVME/saber-packs/inkling-2-mini-nvfp4` | Self-contained weight-pack directory |
| `SABER_SHARED` | `$SABER_REPO/.cache` | Shared scratch directory |
| `INK_OUT` | `$SABER_SHARED/serve-inkling/run` | Rendered template and serve output |
| `HIP_DEVICES` | `0,1` | Exactly two physical HIP device indices |
| `HOST` | `127.0.0.1` | HTTP bind address passed as `--ink-host` |
| `PORT` | `8080` | HTTP listen port |
| `MODEL` | `Inkling-2-Mini` | Served model ID passed as `--ink-served-name` |
| `MAX_CTX` | `262144` | Tokens per sequence; 140047 real prompt tokens passed at this setting |
| `MAX_SEQS` | `1` | Concurrent sequence slots, 1..8 subject to VRAM |

Useful pass-through serving options:

| Option | Default | Meaning |
|---|---|---|
| `--ink-serve-ctx N` | `MAX_CTX` | Explicit context override |
| `--ink-serve-seqs N` | `MAX_SEQS` | Explicit sequence-slot override |
| `--ink-mtp N` | `2` with the bundled drafter | Draft tokens per verification round; `0` disables |
| `--ink-prefix-cache N` | `0` | Device prefix-cache nodes per rank, 0..16; the 256K JayNet preset uses `1` with `--ink-mtp 0` |
| `--no-ink-serve-graph` | Graph replay on | Eager decode/verify control; also disables the drafter |
| `--verbose` | Off | Debug logging |

Prefix-cache hits populate `usage.prompt_tokens_details.cached_tokens` on non-streaming and streaming responses. The 256K JayNet preset enables one node and disables the drafter to fit it; the standalone launcher defaults to drafter-on/cache-off. The real JayNet acceptance passed non-streaming and streaming tool calls, tool-result follow-up, separated reasoning, and exact cold/warm output parity. The third identical 204-token prompt reported `cached_tokens: 194`, including on a streamed fourth request. The 256K cache/no-drafter boot uses 22.77 GiB per rank. SIGTERM through JayNet stopped both ranks and released the GPUs.

## Occamy 1.0 TP2 (MXFP4 W4A8 + W4A8-MTP)

The recommended Occamy configuration runs from self-contained **MXFP4 W4A8**
target (`17.97 GiB`) and **W4A8-MTP** draft (`430 MiB`) packs on two consecutive
GPUs via `tools/serve_occamy_native.sh`:

```bash
cd /srv/saber-jaynet-dev
/opt/rocm/bin/rocm-smi --showpids  # confirm both cards are free first
OCCAMY_W4A8_PACK=/srv/models/saber-models/saber-packs/occamy-1.0-mxfp4-w4a8 \
  OCCAMY_MTP=/srv/models/saber-models/saber-packs/occamy-1.0-mtp-mxfp4-w4a8 \
  SPEC_DEPTH=2 HOST=127.0.0.1 PORT=8090 \
  tools/serve_occamy_native.sh --no-build
```

Rank 0 spawns rank 1 automatically. Wait for `occamy listening`, then check:

```bash
curl -fsS http://127.0.0.1:8090/v1/models
```

The default model ID is `occamy-1.0` (with alias `occamy`). Stop with `Ctrl-C`
in the foreground terminal (or SIGINT to the process group) and confirm both
ranks release the GPUs.

### Building W4A8 packs

```bash
./target/release/saber occamy-w4a8-pack \
  --checkpoint /path/to/occamy-1.0-bf16 \
  --out /srv/models/saber-models/saber-packs/occamy-1.0-mxfp4-w4a8

./target/release/saber occamy-mtp-w4a8-pack \
  --mtp /path/to/mtp-trained.safetensors \
  --out /srv/models/saber-models/saber-packs/occamy-1.0-mtp-mxfp4-w4a8
```

Both builders refuse to overwrite an existing directory and write SHA-256
manifests. The self-contained target pack bundles config, tokenizer, and chat
template so the source BF16 checkpoint does not need to stay on disk after
packing.

### Capabilities, performance, and parameters

- **Execution (`v0.10.0`–`v0.11.1`):** MXFP4 W4A8 routed/dense/MTP weights,
  FP32 GDN state, BF16 KV, zero-rollback multi-row GDN (`state_len_max = 3 +
  spec_depth`) and causal multi-query Attention verify, batched seam sampling
  (`CMD_SPEC_SEAM` / `CMD_SPEC_SEAM_PEN`), HIP-Graph capture for verify and
  draft passes (`--no-capture` opt-out), and multi-split (`splits=64`) KV decode
  attention.
- **Measured on 2× R9700 (`v0.11.1`, W4A8 + W4A8-MTP `SPEC_DEPTH=2`, 262K
  context):** **236.6 tok/s @ 2K** and **223.9 tok/s @ 16K** decode,
  **252–260 tok/s** greedy code, **~199 tok/s** sampled chat, and **0.36 s**
  tool calls.
- **Prefix cache & OpenAI plane:** device-resident exact-token prefix cache
  (`--prefix-cache-mib`, default `4096` MiB/rank; `0` disables) reporting
  `usage.prompt_tokens_details.cached_tokens`; greedy and sampled decoding with
  penalties, seeds, completion logprobs, SSE streaming, Qwen3 reasoning, and
  XML tool calls/history. Single-slot (`MAX_REQUESTS=1`) is required with MTP.
- **Legacy FP8/BF16 fallback:** omit `OCCAMY_W4A8_PACK` and set `OCCAMY_FP8`,
  `OCCAMY_LAYERS`, `OCCAMY_GLOBALS`, and `OCCAMY_CHECKPOINT` (plus optional
  BF16 `OCCAMY_MTP` safetensors file).

| Parameter | Default | Meaning |
|---|---|---|
| `OCCAMY_W4A8_PACK` | Unset | Self-contained MXFP4 W4A8 target pack directory (recommended) |
| `OCCAMY_MTP` | Unset | W4A8-MTP pack directory (or legacy BF16 `.safetensors` file) |
| `SPEC_DEPTH` | `1` (use `2` for W4A8-MTP) | Draft tokens per verification round (`1..3`) |
| `MAX_CTX` | `262144` | Per-request prompt + generation limit |
| `MAX_ROWS` | `64` | Prefill rows per chunk (`1..64`) |
| `MAX_REQUESTS` | `1` | Independent request-state slots (`1` required with MTP) |
| `HOST` / `PORT` | `127.0.0.1` / `8090` | HTTP bind address and port |
| `MODEL` | `occamy-1.0` | Served model ID (`occamy` is always an alias) |
| `CHAT_TEMPLATE` | Bundled in pack | Optional Jinja template override |
| `--no-capture` | Graph capture on | Pass-through flag to disable HIP-Graph capture/replay |
| `--prefix-cache-mib N` | `4096` | Pass-through per-rank prefix-cache budget (`0` disables) |

## Qwen4-35B-A3B (Native FITQ / EXL3 & Legacy W4A8 + DFlash2)

`tools/serve_qwen4_native.sh` automatically selects between:

- **Upstream native FITQ / EXL3 (`saber engine`, preferred):** activated automatically when `QWEN4_PACK` / `PACK` points to a `.fitq` file, a FITQ 2.0 directory with `fitq_manifest.json`, or an EXL3 directory (or when `$SABER_NVME/models/fitq-qwen4/Qwen4-35B-A3B-FITQ` exists). Supports both **TP=2** (`SABER_ONE_PROC=1` single-process dual-GPU) and **1-GPU TP=1** (`--tp 1`), up to `1,048,576` context, anchored D-Flash 2 `t6` drafter, native vision (`--fn-vision lazy`), and batched ragged prefill.
- **Legacy JayNet W4A8 / MACaQ (`saber qwen4-serve`, TP=2):** activated when `QWEN4_PACK` / `PACK` points to a legacy Saber pack (`manifest.json`), serving `Qwen/Qwen4-35B-A3B` (`qwen4_moe`: 40 layers, 4-stream Hyper-Connections, layer-1 host-streamed PLE n-gram table, GDN + sparse top-512 QSA GQA8, EP2 256-expert MoE) from self-contained **MXFP4 W4A8 + PLE** or **MACaQ W4A8-iu8** packs with DFlash2 (`block_size=8`, taps `[19, 23, 27, 31, 35]`).

```bash
cd /srv/saber-jaynet-dev
/opt/rocm/bin/rocm-smi --showpids  # confirm required cards are free first
HOST=127.0.0.1 PORT=8090 tools/serve_qwen4_native.sh --no-build
# Single-GPU FITQ/EXL3 (TP=1):
DEVICE=0 HOST=127.0.0.1 PORT=8090 tools/serve_qwen4_native.sh --tp 1 --no-build
```

Pass `--no-dflash2` (or `USE_DFLASH2=0`) to run target-only without the drafter.
`--no-capture` disables HIP-Graph capture/replay on the legacy `qwen4-serve` path only.
Wait for `/v1/models` (default model ID `qwen4-35b-a3b`), and stop once with `Ctrl-C` / SIGINT to the process group and confirm GPUs are released.

### Building Qwen4 W4A8 + DFlash2 packs

```bash
./target/release/saber qwen4-w4a8-pack --all-layers \
  --checkpoint /srv/models/radconv/qwen4-35b-a3b \
  --out /srv/models/saber-models/saber-packs/qwen4-35b-a3b-mxfp4-w4a8

./target/release/saber qwen4-dflash2-pack \
  --checkpoint /srv/models/radconv/qwen4-35b-a3b-dflash2 \
  --out /srv/models/saber-models/saber-packs/qwen4-35b-a3b-dflash2

# Optional: pack BF16 native vision tower from unsloth/Qwen4-35B-A3B-GGUF mmproj-F32.gguf
./target/release/saber qwen4-pack-vision \
  --gguf /path/to/mmproj-F32.gguf \
  --out /srv/models/saber-models/saber-packs/qwen4-35b-a3b-mxfp4-w4a8/vision
```

When `<pack>/vision/rank0.pack` is present, `tools/serve_qwen4_native.sh` auto-enables native multimodal `image_url` serving (`852 MiB`/rank BF16, 3D M-RoPE); pass `--no-vision` (or `USE_VISION=0`) to disable or `--vision-max-patches N` (`VISION_MAX_PATCHES`) to cap image patch count.

### Capabilities and measured performance

- **Execution:** TP2/EP2 MXFP4 W4A8 weights (`lm_head=w4`, `mxfp4_gemm_folded`
  for `MAX_ROWS > 64`), host-streamed `PleTier` LRU cache (buffered OS page
  cache by default, `--ple-direct` opt-in, `PLE_CACHE_MIB=4096`, `PLE_QD=32`,
  anchor PLE prefetch overlapped with DFlash2 GPU proposal), zero-rollback
  multi-row GDN (`conv_slots = 2 + 8`) & PLE (`PLE_HIST = 17`) verification,
  true sparse top-512 QSA attention above 2,050 tokens (`flashnext_qsa128`
  re-tiled decode selection + multi-CTA `q4_qsa_attn_prefill_h256_gqa8_bf16kv_bq32`
  with `Skip::Wave` at `MAX_ROWS=256`), 8-wave parallel DFlash2 sliding-window
  attention (`q4_dflash_attn_h128_gqa8_causal_w8`), lossless shared-exponential-race
  coupled drafting for sampled requests (`--no-spec-couple` opt-out), tuned MoE
  verify widths (`--spec-verify-width 6` greedy, `--spec-sampled-width 5`
  sampled), HIP-Graph capture (`--no-capture` opt-out) across both dense and
  banded sparse-QSA decode/verify + DFlash2 proposal passes, GPU top-64 seam
  sampling with batched pinned transfers, and device-resident prefix caching
  (`PREFIX_CACHE_MIB=8192`, including DFlash2's 5-layer sliding-window KV ring)
  with `usage.prompt_tokens_details.cached_tokens`.
- **Measured on 2× R9700 (HIP Graphs ON, W4A8 + DFlash2, `13.15 GiB`/rank VRAM
  @ 262K ctx / 1 slot):**
  - Short context (46–48 tok): **181.2 tok/s** greedy (`T=0`), **137.5 tok/s**
    sampled (`T=1.0, top_p=0.95, top_k=20`).
  - Sparse QSA 8.5K–8.8K context: **4,650 tok/s** prefill, **157.9 tok/s**
    greedy decode, **119.1–142.6 tok/s** sampled decode (`T=1.0`).
  - Sparse QSA 31.8K context: **4,408 tok/s** prefill (**5.0×** over `v0.12.0`),
    **113.4 tok/s** sampled decode (`T=1.0`, **+55%** over `v0.12.0`).
  - Parity (`v0.12.0`+): `4/4` exact greedy parity vs CPU BF16 reference
    (`qwen4-quality`), `64/64` exact DFlash2 and HIP-Graph parity, exact
    `max_rows=256` vs `64` sparse-QSA greedy parity, and bit-exact seeded
    sampling parity between coupled ON and `--no-spec-couple`.

## Ripple-65B Preview TP2 (experimental)

Single-request TP2 server for `Ripple-65B-Preview` + `DFlash2` (`131,072`
maximum validated context; 256K exceeds drafter position/VRAM limits). NVFP4→MXFP4
target conversion and BF16→FP8 drafter conversion are lossy.

```bash
cd /srv/saber-jaynet-dev
/opt/rocm/bin/rocm-smi --showpids
PORT=8080 MAX_CTX=131072 tools/ripple_serve_native.sh --no-build
```

- **Default assets:** target pack
  `/srv/models/saber-models/saber-packs/ripple-65b-preview-mxfp4-tp2`, drafter
  `/srv/models/saber-models/saber-packs/ripple-65b-dflash2-fp8-runtime-tp2`,
  metadata checkpoint `/srv/models/saber-models/models/Ripple-65B-Preview-NVFP4`
  (source safetensors removed; reconversion requires redownloading).
- **Overrides:** `--target-only`, `HOST` (`127.0.0.1`), `PORT`, `SERVED_NAME`
  (`Ripple-65B-Preview`, aliases `ripple` / `ripple-65b`), `MAX_CTX` (`131072`),
  `MAX_ROWS` (`64`), `RIPPLE_PACK`, `RIPPLE_DRAFT`, `RIPPLE_CHECKPOINT`,
  `HIP_DEVICES` (`0,1`).
- **Limits & stop:** greedy prefix cache covers one conversation with a 4,096-token
  local-attention preservation ring (sampled requests use full prefill);
  supports Qwen3 reasoning/tools, `cached_tokens` telemetry, sampling/penalties,
  and completion logprobs. Stop with Ctrl-C or SIGINT/SIGTERM to the rank-0
  leader PID and verify both GPUs are released.

## Minimal API smoke test

Set `MODEL` to the ID returned by `/v1/models`, then run:

```bash
MODEL=Qwen3.8-Flash-Next  # use Qwen3.8 for the 27B server
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 16,
    "stream": false
  }'
```

For JayNet, use the same endpoint and model ID with its normal OpenAI client, tool definitions, streaming setting, and coding prompts.

## NemoChonk-Nano-95B-A7B-Preview TP2 (Native FITQ EP=2/TP=2)

Single-process dual-GPU server (`nemochonk-serve`) for Mistral 5 Nano Preview
(`40` blocks: 32 GDP linear-attention + 8 DSA sparse MQA layers, 3-stream wide
residuals, 512-expert latent MoE top-10 active, Tekken v15 262K vocab) loading
FITQ 1.0 or sharded FITQ 2.0 directly. The example enables DFlash2.
Omit the drafter variable and unset `SABER_DFLASH2` and `SABER_DRAFT_PACK`
for target-only generation.

```bash
cd /srv/saber-jaynet-dev
/opt/rocm/bin/rocm-smi --showpids  # confirm both cards are free first
NEMOCHONK_MODEL=/srv/models/saber-models/models/nemochonk-nano-95b-fitq2 \
  NEMOCHONK_DFLASH2=/srv/models/saber-models/models/nemochonk-nano-95b-dflash2 \
  HOST=127.0.0.1 PORT=8090 tools/serve_nemochonk_native.sh --no-build
```

Use `reasoning_effort` with `none`, `low`, `high` or `max`. The default for
generation is high. With `enable_thinking=false` or effort `none`, the renderer
writes the explicit `none` model setting and ends the generation prompt with
`[THINK][/THINK]`. Historical assistant messages also receive a reasoning
block, empty when no reasoning was supplied. Consecutive user messages
share one instruction block. A truncated reasoning block stays separate
from visible content and tool calls.

Build the binary once with `cargo build --release -p saber-cli --bin nemochonk-serve`
(or omit `--no-build`). Check readiness on `GET /v1/models` and stop once with
`Ctrl-C` / SIGINT to the process group.

| Parameter | Default | Meaning |
|---|---|---|
| `NEMOCHONK_MODEL` / `SABER_PACK` | `/srv/models/saber-models/models/nemochonk-nano-95b-fitq` | Directory containing `tekken.json` and either `model.fitq` or `fitq_manifest.json` with its shards |
| `NEMOCHONK_DFLASH2` | unset | Matching draft directory, falling back to `SABER_DFLASH2` then `SABER_DRAFT_PACK` |
| `NEMOCHONK_BIN` | `$SABER_REPO/target/release/nemochonk-serve` | Server binary path |
| `HOST` / `PORT` | `127.0.0.1` / `8090` | HTTP bind address and port |
| `HIP_DEVICES` | `0,1` | Two physical HIP device indices |
| `MAX_CTX` | `131072` | Maximum context length |
| `MAX_CHUNK` | `64` | Prefill chunk size |
| `MODEL` | `NemoChonk-Nano-95B-A7B-Preview` | Served OpenAI model ID |
| `SABER_NEMO_PREFIX_CACHE` | `1` | Set to `0` before launch to disable prompt checkpoints |

The server stores up to six exact token prefixes per process in GPU memory.
Each slot holds one chunk-aligned checkpoint up to 256, 1024, 2048, 4096,
8192 or 32768 tokens, subject to context size. Prefill resumes at the
longest matching saved boundary and always runs the final chunk to produce
logits. Short requests can replace short checkpoints while preserving longer
ones. Generated tokens are never indexed. Cancellation or failure discards
the slots written by that request. Restarting clears all slots.

Both ranks restore attention keys, values, index keys and GDP state together.
Rank zero also restores the DFlash2 rings and cursor when drafting is enabled.
With 131072 context and 64-token chunks on the FITQ2 model the cache uses
695 MiB on GPU 0 with DFlash2 and 635 MiB on GPU 1. If either rank cannot
allocate the cache with 512 MiB headroom, both continue without it.
Check `usage.prompt_tokens_details.cached_tokens` for a single response or
`saber:cached_prompt_tokens_total` for cumulative reuse. Total prompt tokens
include reused tokens. Server prefill throughput counts fresh tokens only.

The gfx1201 NemoChonk kernel accumulates local expert contributions in
router order and selects tied sparse attention entries in token order.
This also applies with the cache disabled. It can change outputs relative
to older builds and adds some cold prefill cost. Compare cache settings
using the same kernel, weights, seed and draft configuration.

For a reproducible parity check, use a fresh isolated loopback server with
`MAX_CHUNK=64` and the default context. Start with `SABER_NEMO_PREFIX_CACHE=0`
and run the first command. Stop the test server, verify both GPUs are free,
then start the same model with caching enabled and run the second command.
Use a new reference path for each model and drafter configuration.

```bash
python3 tools/check_nemochonk_cache.py --port 18191 --record /tmp/nemo-reference.json
python3 tools/check_nemochonk_cache.py --port 18191 --compare /tmp/nemo-reference.json
```

## Native dense FITQ on gfx1201

For a target-only 27B FITQ checkpoint such as Hemmingway 1.5, opt in per
process. Check both GPUs are free first. Use the directory containing
`model.fitq`, `tokenizer.json` and `chat_template.jinja`.

```bash
/opt/rocm/bin/rocm-smi --showpids
SABER_DENSE_FITQ=1 PACK="$CHECKPOINT" DRAFT= tools/serve_27b_native.sh --tp 2
```

A successful opt-in prints `dense FITQ: native GPU decoder`. In JayNet set
`SABER_DENSE_FITQ=1` in the 27B FITQ preset and leave `MTP_MODEL` empty.
Use a Saber build containing this feature and the matching
`prebuilt/gfx1201/dense_fitq` code object and manifest. Remove the setting
or use `0` to restore CPU conversion to MACaQ. Keep the default for drafts.

The native path gathers rank-local tiles directly from t3p5, t4, t5, t6 and
plain8 matrices. It keeps the original scales and signs, uses BF16 for the
small exact BA projections and keeps the existing embedding and output head
paths. The kernel reverses the H32 activation transform on the existing i8
edge, applies the source input rotation, multiplies via FP16 WMMA with FP32
accumulation, then applies output scaling and rotation. Input rotation
blocks must be 128 or 1024 and output blocks 128. Misaligned shards are
rejected. No persistent converted weight file is needed.

For a CPU-only TP2 check run
`SABER_DENSE_FITQ=1 cargo run --release -p saber-mem --example check_dense_fitq -- "$CHECKPOINT"`.
With the GPUs free, `tools/dense_fitq/check.sh` compares synthetic GEMMs
against the CPU decoder. This checks numerical error, not writing quality.
