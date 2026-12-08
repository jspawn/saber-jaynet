# Saber JayNet

A JayNet-oriented fork of [GGZ14's Saber Engine](https://github.com/GGZ14/saber-engine).

**Thank you to GGZ14 and all Saber contributors for designing, building, and publishing the original engine.** This fork keeps the upstream implementation and its documentation available while adding host-native operation, JayNet-facing serving behavior, and several experimental model ports. It is not an official GGZ14 release.

## What this fork adds

- **Native ROCm builds and serving:** build and run directly on Linux with Cargo, a host ROCm runtime, and the shipped `gfx1201` code objects. Docker and Podman are not required by the `tools/*_native.sh` launchers; the upstream container workflow remains available.
- **JayNet integration:** foreground launchers, loopback serving where supported, coordinated TP2 shutdown, hardened fatal teardown / prefill-sync handling, raised `NOFILE` soft ulimit (`65536`) for multi-shard Flash-Next checkpoints, health/model/metrics endpoints, OpenAI-compatible tool calling and tool-result history, streaming, usage accounting, and `cached_tokens` telemetry. The JayNet preset and process-manager glue lives in the separate JayNet development tree.
- **Model and pack tooling:** additional configuration parsers, pack planners/builders (including `saber occamy-w4a8-pack` and `saber occamy-mtp-w4a8-pack`), model executors, persistent servers, HIP kernels, and prebuilt GPU code objects for the models below.
- **Serving, parsing, and caching improvements:** incremental streaming tool-argument parsing (closed `<parameter=...>` caching and direct schema coercion), forced `tool_choice` and stop-string abort fixes, sampled speculative-verification parity, penalty/logprob support in the model-specific servers, DaisyRose leading-system (`CutKind::Sys`) and dual-cut `snap_points` prefix caching, and Flash-Next assistant-boundary tree cuts (`--fn-prefix-tree-cuts asst`), drive-cache key isolation (`pcache_tree_tag`), trailing-system template, and `cached_tokens` reporting.
- **TP2 W4A8 & Occamy performance work:** `macaq_iu8` split-K / Row-3 kernel hardening (`SABER_IU8_KS_TARGET`), 1.09 GiB TP2 IPC `ar_scratch` VRAM reclamation, bit-exact P27-1d split prefill AllReduce overlap for `gemm_i4a8`/`gemm_i8a8`, and Occamy MXFP4 W4A8 + W4A8-MTP (`v0.10.0`–`v0.11.1`) with zero-rollback multi-row GDN / causal Attention verify, batched seam sampling, HIP-Graph capture, and multi-split (`splits=64`) KV decode attention.
- **Native kernel development:** the `saber-kbuild --host` path and model-specific numerical probes, parity harnesses, and performance diagnostics.

The additional ports are experimental, text-only, and primarily target two AMD Radeon AI PRO R9700 GPUs. Model weights and packs are not bundled. Host builds and the selected Rust/Python test suites pass; not every model and configuration has completed GPU acceptance from the unified tree.

## Additional experimental models

| Model | Support in this fork | Current scope |
|---|---|---|
| [DaisyRose-27B](https://huggingface.co/RadixArk/DaisyRose-27B) | TP2 serving from MXFP4 or locally calibrated MACaQ W4A8-iu8 packs with BF16 heads, DFlash2 (`ancestor9` greedy + sampled tree verification, deferred drafter store), `SABER_IU8_KS_TARGET=32`, bit-exact P27-1d split prefill AllReduce overlap, `-1.09 GiB` TP2 IPC scratch reclamation, trailing-system chat template, and dual-cut leading-system + conversation-boundary prefix snapshots | W4A8/DFlash passed serving, fixed-prompt parity, full GSM8K (1,286/1,319), six 32K/120K needle probes, and forced `tool_choice` / streaming tool-arg fixes. 262,144-token default context with ~18.8 GiB/rank KV headroom |
| [Ripple-65B-Preview](https://huggingface.co/ricursiveAI/Ripple-65B-Preview) + [DFlash2](https://huggingface.co/ricursiveAI/Ripple-65B-Preview-DFlash2) | TP2 target/drafter execution, FP8 KV, sampling/logprobs, OpenAI tool history, streaming, and conversation-prefix reuse | 131,072-token configured maximum; NVFP4-to-MXFP4 target conversion and BF16-to-FP8 drafter conversion are lossy |
| [Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1) | TP2 model/config support, pack planning, HIP attention kernels, and a persistent OpenAI-compatible server | Experimental MXFP4 port with a 262,144-token configured context |
| [Occamy 1.0](https://huggingface.co/Accio-Lab/occamy-1.0) | TP2 **MXFP4 W4A8** (`saber occamy-w4a8-pack`, 17.97 GiB self-contained pack) + **W4A8-MTP** (`saber occamy-mtp-w4a8-pack`, 430 MiB, `SPEC_DEPTH=2`) with zero-rollback multi-row GDN & causal Attention verify, batched seam sampling, HIP-Graph capture (`--no-capture` opt-out), multi-split (`splits=64`) KV decode attention, device-resident prefix caching with `cached_tokens` telemetry, and legacy FP8/BF16 fallback | Measured on 2× R9700 (`v0.11.1`, W4A8 + W4A8-MTP `spec_depth=2`): **236.6 tok/s @ 2K** and **223.9 tok/s @ 16K** decode, **252–260 tok/s** greedy code, **~199 tok/s** sampled chat, and **0.36 s** tool calls at 262,144 configured context |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) + [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | TP2/EP2 **MXFP4 W4A8 + PLE** (`saber qwen4-w4a8-pack`, 18.67 GiB GPU + 38.15 GiB host PLE table) + **DFlash2** (`saber qwen4-dflash2-pack`, 753.76 MiB BF16, `block_size=8`, taps `[19, 23, 27, 31, 35]`) + native **BF16 Vision Tower** (`saber qwen4-pack-vision` from `unsloth/Qwen4-35B-A3B-GGUF` `mmproj-F32.gguf`, 852 MiB/rank, 3D M-RoPE `image_url` serving), 4-stream HC (`qwen4_hc`), host-streamed PLE (`qwen4_ple`), sparse top-512 QSA (`qwen4_qsa_attn`), HIP-Graph capture (`--no-capture` opt-out, dense + sparse QSA verify + DFlash2 proposal), zero-rollback multi-row GDN/PLE verify, GPU seam sampling, and device prefix caching (`tools/serve_qwen4_native.sh`) | Measured on 2× R9700 (`v0.12.2`–`v0.13.0`, HIP Graphs ON, 13.15 GiB/rank VRAM @ 262K ctx / 1 slot): `4/4` CPU BF16 reference parity, `64/64` DFlash2 & graph bit-exact parity, **181.2 tok/s** greedy / **137.5 tok/s** sampled (short ctx), **4,650 tok/s** prefill & **157.9 tok/s** greedy decode @ 8.5K sparse QSA, **4,408 tok/s** prefill & **113.4 tok/s** sampled decode @ 31.8K, plus native multimodal `image_url` serving |
| [Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) | Native recurrent-depth adapter on stock Flash-Next trunk8 pack (`--fn-loop-adapter`, `--fn-loop-passes T`, `--fn-loop-cd-omega`, env `FN_LOOP_ADAPTER` / `FN_LOOP_PASSES` / `FN_LOOP_CD_OMEGA` in `tools/serve_flashnext_native.sh`): pre-folded 4-stream Hyper-Connections workspace entry & cross-pass mixer (`flashnext_loop.hip` / `flashnext_loop.hsaco`), 210 TP2-sharded rank-16 per-pass/coda LoRA hooks (zero extra AllReduces), per-pass GDN/QSA KV state scaling (`49 + 16*(T-1)` logical layers), HIP-Graph capture, and MTP-3 speculative decoding | Measured on 2× R9700 (`v0.13.0`, `T=2`, HIP Graphs ON, MTP-3 ON, FP8 KV, `--fn-vision lazy`, 202.5 MiB weights + 480 MiB buffers/rank, 764 MiB free VRAM/rank): **139.6 tok/s** sustained decode (**3.21 tok/step**, 73.6% MTP-3 acceptance), **~2,850 tok/s** prefill on 12.3K-token needle recall, and verified executable code generation |

See [STARTSTOP.md](STARTSTOP.md) for native startup, shutdown, launcher parameters, and Ripple's condensed limits, and [occamy-conversion.md](occamy-conversion.md) for the Occamy implementation history. The native-host section near the end of this README covers the established 27B and Flash-Next launchers.

The sections below retain the upstream Saber overview and operating documentation, including the original container-based workflow.

## Upstream Saber overview

A Rust inference engine for the Qwen3.8 family on AMD Radeon AI PRO R9700 (gfx1201 / RDNA4).
Kernels ship as HIP code objects plus a manifest, the host owns every launch decision, and one
resolved plan replaces a flat environment-variable namespace. The server speaks the OpenAI API.

**Qwen3.8-27B** runs at tensor-parallel 2 on two R9700s with the DFlash2 speculative drafter. The
default weights are the **MACaQ W4A8-iu8 NARI3** pack ([`Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER):
the W4A8-iu8 pack [`Launch80/Qwen3.8-27B-MACaQ-W4A8-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-W4A8-SABER)
with its int4 codes re-calibrated for agent work; see "The NARI3 re-calibration" below) with its W4A8-iu8 drafter ([`Launch80/Qwen3.8-27B-DFlash2-Drafter-W4A8-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-DFlash2-Drafter-W4A8-SABER)):
every decoder linear runs on the R9700's int8 matrix cores (per-row int4 weights, int8 for 19 of them; per-token
int8 activations), with a top-5 KL to BF16 of 0.02134 (0.02258 for the MACaQ MXFP4 pack). It measured
229-231 tok/s single stream and 640-644 tok/s at 8 concurrent streams (BetterBench `--quick`), TTFT p50 38 ms
and about 5,200 tok/s prefill, all with the FP8 drafter (the W4A8-iu8 drafter adds +2.9 % single stream), with
a 262,144-token context, prefix caching on by default and optional vision; see "The MACaQ W4A8-iu8 27B (the
default)" below.
It also runs on **one card** (TP=1, `tools/serve_27b.sh --tp 1`) with smaller context and concurrency
defaults; see "One card (TP=1)" below. The previous default, the MACaQ MXFP4 pack
([`Launch80/Qwen3.8-27B-MACaQ-MXFP4-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-MXFP4-SABER)), is
one flag away: `tools/fetch_packs.sh 27b-macaq` and `tools/serve_27b.sh --weights macaq`.
**Qwen3.8 Flash-Next** (MoE) is served by the same binary, by default with its routed and shared experts in
Saber's MACaQ int4 format ([`Launch80/Qwen3.8-Flash-Next-MACaQ-SABER`](https://huggingface.co/Launch80/Qwen3.8-Flash-Next-MACaQ-SABER));
the MXFP4-expert pack is the one-variable rollback (`FN_EXPERTS_FMT=mxfp4`).
**Inkling 2 Mini** (MoE, 128 experts top-8, a looped middle) is served by the same binary on two cards (TP=2) or one
(TP=1) from a self-contained 20.73 GB pack ([`Launch80/Inkling-2-Mini-NVFP4-SABER`](https://huggingface.co/Launch80/Inkling-2-Mini-NVFP4-SABER)):
the model's own NVFP4 / MXFP8 experts and an 8-bit attention trunk, with a DFlash2 drafter
([`Launch80/Inkling-2-Mini-DFlash2-SABER`](https://huggingface.co/Launch80/Inkling-2-Mini-DFlash2-SABER), 1.3 GB) by
default; see "Inkling 2 Mini" below.

## What you need

| | |
|---|---|
| GPUs | 2x Radeon AI PRO R9700 (gfx1201), PCIe; one card works for TP=1 |
| OS / runtime | Linux with the ROCm kernel driver (`/dev/kfd`, `/dev/dri`) and **podman or docker** |
| Host | a fast NVMe for the weight packs (`/mnt/nvme/saber-packs`, or any storage root with `SABER_NVME`; 27B about 28 GB; Flash-Next 210.6 GB: the 71.1 GB MACaQ pack plus the 139.5 GB of its original checkpoint it reads, under `models/`; Inkling 2 Mini 22.0 GB: the 20.73 GB pack and its 1.3 GB DFlash2 drafter) |
| Weights | the prebuilt packs from `tools/fetch_packs.sh`: 27B ~28 GB (`27b-macaq-w4a8-nari3`, TP=2) or ~26 GB (`27b-macaq-w4a8-nari3-tp1`, one card); Flash-Next `flashnext` = the 71.1 GB MACaQ pack + 83 of the checkpoint's 131 shards (139.5 GB) = 210.6 GB (the MXFP4 rollback, `flashnext-mxfp4`: 74.2 GB + the same 83-shard subset = 213.7 GB); Inkling 2 Mini `inkling` = the 20.73 GB pack + the 1.3 GB DFlash2 drafter pack, no checkpoint download |

All builds and GPU runs happen inside the dev container, so the host needs no ROCm toolchain.

## Podman or docker

Every launcher in `tools/` runs on either. It uses podman when installed, otherwise docker; force
one with `SABER_CONTAINER`:

```bash
SABER_CONTAINER=docker tools/serve_27b.sh --no-build
export SABER_CONTAINER=docker      # or set it once for the shell
```

| | podman (rootless) | docker |
|---|---|---|
| GPU access | `--device /dev/kfd --device /dev/dri --group-add keep-groups` | same devices, plus `--group-add <gid>` for the owners of `/dev/kfd` and `/dev/dri/*` (usually `video` and `render`) |
| File ownership | container root maps to you | the launchers pass `--user $(id -u):$(id -g)`, so `.cache/` stays yours |
| Logs / stop | `podman logs -f saber-27b-serve` | `docker logs -f saber-27b-serve` |

Your user needs read/write on `/dev/kfd` and `/dev/dri/renderD*` (`sudo usermod -aG video,render $USER`,
then log in again). On an SELinux host the launchers already pass `--security-opt label=disable`.
The shim is `tools/lib/container.sh` (it sets `CTR`, `CTR_GPU` and `CTR_USER`); a new script sources it
and calls `"$CTR" run "${CTR_GPU[@]}" ...`.

`tools/build-image.sh` needs nothing but the container runtime and network: it builds
[`Containerfile.public`](Containerfile.public) on a public ROCm 7.x base
(`docker.io/rocm/dev-ubuntu-24.04:7.2.4`; pick another with `SABER_ROCM_IMAGE`) plus Rust and
bindgen. The image compiles the whole
workspace and builds kernels with `hipcc`. It has not yet booted a model; the project's own image
carries a newer ROCm (HIP 7.16, ROCr 1.21), and on the public 7.x tags each rank may spin more CPU
in ROCr's async-event loop.

## Pick a model in 60 seconds

`saber models` knows every published model by name: what it is, how big, whether it is on disk, and how to
serve it. It needs only the dev image (`tools/build-image.sh`, once) and a built binary (`tools/saber --build`,
once; `ln -s "$PWD/tools/saber" ~/.local/bin/saber` puts `saber` on your PATH).

```bash
saber models                        # list: name, aliases, size, downloaded?, drafter (* = the default)
saber models info w4a8              # repo, served id, drafter, sizes and shapes per TP, where it lives
saber models pull w4a8              # download it and its drafter (resumable, sha256-verified, checks the disk first)
saber serve --model w4a8            # serve it on :8080 (prints the model id and a curl line to try)
saber serve --model mxfp4 --tp 1    # switch: stop the running one (Ctrl-C), serve another (here on one GPU)
saber models rm mxfp4               # delete it (a drafter another downloaded model uses is kept)
```

- Names are case-insensitive and have short aliases (`w4a8`, `mxfp4`, `default`); a typo gets a
  "did you mean". `saber serve` with no `--model` serves the default (the W4A8 27B).
- **TP** follows your GPUs: two GPUs serve the TP=2 pack, one GPU the TP=1 pack. `--tp 1|2` overrides it,
  `--device N` picks the GPU at TP=1.
- `--dry-run` on `pull` and `serve` shows exactly what would be downloaded and the exact engine and container
  commands, and changes nothing. `--json` on `list` and `info` is for scripts.
- `serve` offers to download a model that is not there yet (`--yes` answers for you). Every other command
  works offline: `list`, `info` and `serve` of a downloaded model never touch the network.
- Any engine flag still works after `--model` and replaces the model's value: `saber serve --model w4a8
  --port 8081 --engine-max-ctx 131072`.
- Packs are cached in `~/.cache/saber/packs/<owner>/<repo>/<tp>` (`SABER_PACKS` or `--packs-dir` moves it).
  Already used `tools/fetch_packs.sh`? `export SABER_PACKS=/mnt/nvme/saber-packs` and the packs it downloaded
  there are found and served in place (never re-downloaded, never deleted by `saber models rm`).
- **Your own models:** add a `[[model]]` block to `~/.config/saber/models.toml`; an entry with a shipped
  model's name replaces it, and `default = "<name>"` there changes the default. See
  [docs/MODELS.md](docs/MODELS.md) for the schema, the cache layout, TP handling and drafter sharing.
- Private or gated repos use your own Hugging Face login (`hf auth login`, or `HF_TOKEN`); public ones need
  nothing.

## Guided setup (terminal UI)

```bash
tools/saber-setup
```

A text-mode wizard (Python 3 standard library only, no installs) that does the setup for you:

1. **System** checks the GPU driver, that you have two supported GPUs (one for the 27B at TP=1), podman
   or docker, the dev image, the Hugging Face CLI, and free disk space.
2. **Configure** picks the model (27B or Flash-Next), the parallelism (TP=2 on two GPUs, or TP=1 on one
   GPU for the 27B) and shows a checklist of the common options with our recommended defaults already
   selected: prefix caching, images (vision) off / lazy / on, thinking, max context, concurrent
   sequences, port, packs directory, and which GPU(s) to use. `d` puts everything back to the defaults.
3. **Review & run** shows the exact launch command, what is installed and what is missing, and can
   install the missing pieces (builds the image, downloads the weights, each step asks first), save a
   re-runnable launch script, start the server, or stop it.

Keys: arrows or `j`/`k` move, Space/Enter change a row, `←`/`→` cycle choices, Tab switches page, `q`
quits. Settings are saved to `~/.config/saber/setup.json` and the launch script to
`~/.config/saber/launch-<model>.sh`. `tools/saber-setup --print` shows the plan without the UI.

Parallelism is **TP=2** (both cards) by default, and the wizard lets you choose which two GPUs. For the
27B you can pick **TP=1** instead: it then asks for ONE GPU, downloads the single-card packs
(`tools/fetch_packs.sh 27b-macaq-w4a8-nari3-tp1`) and launches `tools/serve_27b.sh --tp 1` with the TP=1 context and
sequence defaults (see "One card (TP=1)" below; `tools/saber-setup --tp 1 --print` shows that plan).
Flash-Next is TP=2 only (no single-card Flash-Next pack is hosted), and the wizard says so on its TP=1
row. The engine refuses any other TP (3, 4, ...) by name: it is built for TP=1 and TP=2. The manual
steps below do the same thing without the wizard.

## Get running

Saber runs **two model architectures**, Qwen3.8-27B and Qwen3.8 Flash-Next, from prebuilt weight
packs hosted on Hugging Face. The 27B comes in four quantizations; MACaQ W4A8-iu8 (its NARI3 re-calibration) is the default. Pick one (or several; only one server
runs at a time, they share the cards). You can also build the NVFP4 and Quark 27B packs, and Flash-Next's base
pack, yourself from the original checkpoint: see "Build packs yourself" (the MACaQ packs are published
ready-made only).

| | Qwen3.8-27B (MACaQ W4A8-iu8 NARI3, the default; the pre-NARI3 W4A8-iu8 pack is `--weights macaq-w4a8`) | Qwen3.8-27B (MACaQ MXFP4) | Qwen3.8-27B (NVFP4) | Qwen3.8-27B (Quark AWQ MXFP4) | Qwen3.8 Flash-Next (MoE, MACaQ experts, the default) |
|---|---|---|---|---|---|
| Source checkpoint | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (BF16), quantized with a MACaQ recipe ([arXiv:2611.10649](https://arxiv.org/abs/2611.10649)) | the same | [`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) | [`amd/Qwen3.8-27B-Quark-AWQ-MXFP4`](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4) | [`amd/Qwen3.8-Flash-Next-Quark-MXFP4`](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4) |
| Download | about 28 GB (TP=2) / 26 GB (TP=1), drafter included | about 29 GB (TP=2) / 28 GB (TP=1), drafter included | about 26 GB | about 29 GB (TP=2) / 28 GB (TP=1) | about 70 GB of packs **plus the original 170 GB checkpoint** (see below) |
| Hugging Face | [`Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER) + [`Launch80/Qwen3.8-27B-DFlash2-Drafter-W4A8-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-DFlash2-Drafter-W4A8-SABER) | [`Launch80/Qwen3.8-27B-MACaQ-MXFP4-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-MXFP4-SABER) (+ the drafter from the Quark repo) | [`Launch80/Qwen3.8-27B-NVFP4-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-NVFP4-SABER) | [`Launch80/Qwen3.8-27B-Quark-AWQ-MXFP4-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-Quark-AWQ-MXFP4-SABER) | [`Launch80/Qwen3.8-Flash-Next-MACaQ-SABER`](https://huggingface.co/Launch80/Qwen3.8-Flash-Next-MACaQ-SABER) + 83 shards of the checkpoint (the MXFP4 rollback: [`Launch80/Qwen3.8-Flash-Next-SABER`](https://huggingface.co/Launch80/Qwen3.8-Flash-Next-SABER) + the whole checkpoint) |
| Fetch | `tools/fetch_packs.sh 27b-macaq-w4a8-nari3` (TP=2); `tools/fetch_packs.sh 27b-macaq-w4a8-nari3-tp1` (TP=1) (the pre-NARI3 pack: `27b-macaq-w4a8[-tp1]`) | `tools/fetch_packs.sh 27b-macaq` (TP=2); `tools/fetch_packs.sh 27b-macaq-tp1` (TP=1) | `tools/fetch_packs.sh 27b` (two cards, TP=2); `tools/fetch_packs.sh 27b-tp1` (one card, TP=1, about 25 GB) | `tools/fetch_packs.sh 27b-quark` (TP=2); `tools/fetch_packs.sh 27b-quark-tp1` (TP=1) | `tools/fetch_packs.sh flashnext` (rollback: `tools/fetch_packs.sh flashnext-mxfp4`) |
| Serve | `tools/serve_27b.sh` (two cards); `tools/serve_27b.sh --tp 1` (one card) | `tools/serve_27b.sh --weights macaq` (two cards); `--weights macaq --tp 1` (one card, speed **not measured**) | `tools/serve_27b.sh --weights nvfp4` (two cards); `--weights nvfp4 --tp 1` (one card) | `tools/serve_27b.sh --weights quark` (two cards); `--weights quark --tp 1` (one card, **not yet booted**, see below) | `tools/serve_flashnext.sh` (rollback: `FN_EXPERTS_FMT=mxfp4 tools/serve_flashnext.sh`) |
| Numerics | W4A8 on int8 matrix cores: per-row int4 weights in the MACaQ Hadamard basis, 19 linears per-row int8, per-token int8 activations, the BF16 head (see below) | W4A8: MXFP4 weights behind a block-32 Hadamard + per-channel scale, 19 linears W8A8, fp8 activations, the BF16 head (see below) | W4A8: MXFP4 weights requantized from NVFP4, fp8 activations, fp8 head | W4A8: AMD's MXFP4 weights **as stored** (no requantization), fp8 activations, the checkpoint's bf16 head (see below) | MXFP4 experts as stored, fp8 trunk |

```bash
git clone git@github.com:GGZ14/saber-engine.git && cd saber-engine

# 1. Build the dev image once (ROCm, Rust, hipcc).
tools/build-image.sh

# 2. Pull the weights. Downloads resume if interrupted. Packs land in /mnt/nvme/saber-packs
#    (override with SABER_PACKS); it also needs `pip install -U 'huggingface_hub[cli]'`.
tools/fetch_packs.sh 27b-macaq-w4a8-nari3      # or: flashnext   (or: all = 27b-macaq-w4a8-nari3 + flashnext, both TP=2)
#    One card? use the TP=1 packs instead:  tools/fetch_packs.sh 27b-macaq-w4a8-nari3-tp1   (see "One card (TP=1)" below;
#    `all` does not include them)

# 3. Serve. Builds the release binary, boots both cards, waits for /v1/models.
tools/serve_27b.sh                  # or: tools/serve_flashnext.sh
#    One card (with the 27b-macaq-w4a8-nari3-tp1 packs):  tools/serve_27b.sh --tp 1

# 4. Talk to it.
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "Qwen3.8-27B-MACaQ-W4A8-SABER",
  "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
  "max_tokens": 128
}'
```

(Use model id `Qwen3.8-Flash-Next` for Flash-Next, `Qwen3.8-27B-MACaQ-MXFP4-SABER` for `--weights macaq`, and `Qwen3.8`
for `--weights nvfp4` / `--weights quark`.)

**The MACaQ MXFP4 27B (the previous default, `--weights macaq`).** `tools/fetch_packs.sh 27b-macaq` downloads the target pack
(`qwen38-27b-macaq7-bc3`, 21.3 GB) from [`Launch80/Qwen3.8-27B-MACaQ-MXFP4-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-MXFP4-SABER), the DFlash2
drafter pack paired with its head (`qwen38-dflash2-drafter-quarkhead`, 8.2 GB, from the Quark repo: the
MACaQ pack's `lm_head` is the BF16 checkpoint's own head, byte-identical to that drafter's), the tokenizer
(`.cache/quark27b.tokenizer.json`, the same file as the Quark model's) and the chat template. The weights
are quantized from the BF16 checkpoint: each quantized linear's input is scaled by a calibrated per-channel
vector and rotated by a 32-point Hadamard transform per 32-element block, with the weight stored in the
same basis; the weights are MXFP4 except 19 output-side projections promoted to W8A8 (fp8 weights, one
scale per 128 x 128 block); activations are fp8 e4m3 per token, the KV cache fp8. **The pack drives the
engine:** the boot log says `macaqhad ... ON` and `macaqw8 ... 19`, and no flag is needed (an ordinary pack
boots as before). Measured at TP=2 on two R9700s, against BF16 (top-5 KL on 76 held-out 32k-token windows):

| | MACaQ pack | earlier calibrated MXFP4 pack (no Hadamard, no W8) | Quark AWQ MXFP4 pack |
|---|--:|--:|--:|
| top-5 KL vs BF16 | **0.0226** (-13.2 %, 95 % CI [-19.4, -7.0]) | 0.0260 | 0.0467 (TP=1) |
| top-1 agreement with BF16 | **94.19 %** | 93.55 % | 91.18 % |
| perplexity (BF16 4.879) | 4.910 | 4.941 | 5.030 |

Task scores tie with the earlier pack (GSM8K 1,282 vs 1,284 of 1,319, thinking mode included; needle tests at
32k and 120k). Speed at TP=2 (262,144 context, 8 sequences, verify widths 1,5,8): BetterBench `--quick` about
215 tok/s single stream and 618 tok/s at concurrency 8, TTFT p50 47 ms, update p99 23.7 ms; decode step
22.9 / 25.9 / 30.6 ms at batch 1 / 4 / 8; cold prefill about 5,000 tok/s at 4k and 16k; a KV pool of about
740k tokens. It serves with `tools/serve_27b.sh --weights macaq` (`--weights macaq-mxfp4` is the same; model id
`Qwen3.8-27B-MACaQ-MXFP4-SABER`); the other packs are `--weights quark` (the Quark AWQ pack, same drafter) and
`--weights nvfp4` (the NVFP4 pack). **One card:** `tools/fetch_packs.sh 27b-macaq-tp1` +
`tools/serve_27b.sh --weights macaq --tp 1` (`qwen38-27b-macaq7-bc3-tp1` 20.2 GB + `qwen38-dflash2-drafter-quarkhead-tp1`
7.7 GB). Its quality was measured (top-5 KL 0.0228 at context 32,768); its KV pool was measured at
boot (below), its speed has not been.

**The MACaQ W4A8-iu8 27B (the default).** The MACaQ MXFP4 pack's per-channel scales and Hadamard
basis with integer weights: every decoder linear's weights are per-row int4 (one f32 scale an output row; the same 19 output-side
projections as the MXFP4 pack are per-row int8 instead), activations are per-token symmetric int8
(absmax / 127) in the same Hadamard basis, and each GEMM is a pure int32 integer loop on gfx1201's int8 WMMA
(`v_wmma_i32_16x16x16_iu8`) with both scales applied once in the epilogue. The lm_head (BF16), the KV cache
(fp8) and everything outside the linears are the MXFP4 pack's. **The pack drives the engine:** the boot log
says `macaqiu8 rank R: macaq_iu8/1 ... (304 iu8 GEMMs: 285 W4 per-row int4 + 19 W8 per-row int8 ...)`, and a
W4A8-iu8 drafter pack adds `macaqiu8d rank R: ...`; no flag is needed, and an ordinary pack boots as before.
It needs an engine built from this tree: an older binary refuses the pack at upload (it asks for MXFP4
records the pack does not carry), and this engine refuses an iu8 pack whose manifest names another format
version (`macaq_iu8/1` for the target, `macaq_iu8d/1` for the drafter).

| Hugging Face repo | contents | TP=2 (`tp2/`) | TP=1 (`tp1/`) |
|---|---|--:|--:|
| [`Launch80/Qwen3.8-27B-MACaQ-W4A8-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-W4A8-SABER) | the target pack + tokenizer + chat template | 20.5 GB | 19.5 GB |
| [`Launch80/Qwen3.8-27B-DFlash2-Drafter-W4A8-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-DFlash2-Drafter-W4A8-SABER) | the W4A8-iu8 DFlash2 drafter (its five linear sites on the same int8 GEMMs) | 7.3 GB | 6.8 GB |
| [`Launch80/Qwen3.8-27B-DFlash2-Drafter-FP8-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-DFlash2-Drafter-FP8-SABER) | the FP8 DFlash2 drafter (the same packs as `qwen38-dflash2-drafter-quarkhead[-tp1]`) | 8.2 GB | 7.7 GB |

**The NARI3 re-calibration (the default).** [`Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER`](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER)
(20.5 GB `tp2/`, 19.5 GB `tp1/`, plus the same tokenizer and chat template) is the W4A8-iu8 pack above in the
same format (`macaq_iu8/1`), with its int4 codes re-calibrated on a 10:90 agent : general masked Hessian and its
scales, norms and GDN records tuned by masked KL on agent traces. Same kernels, size, drafter and model id; on
two cards it measured the same speed as the pack before it (BetterBench `--quick` single 232-245 tok/s, 8
concurrent 660-662 tok/s, TTFT p50 37 ms), GSM8K 484 / 500 vs 487 / 500 paired on the same 500 questions
(McNemar p = 0.55) and needles 16 / 16. `--weights macaq-w4a8` is the one-flag rollback.

Each repo holds one model, the TP=2 pack in `tp2/` and the TP=1 pack in `tp1/`, so you download only the
folder you serve. `tools/fetch_packs.sh` puts that folder where the launcher looks for it:
`qwen38-27b-macaq-w4a8-nari3` (or `qwen38-27b-macaq-w4a8` for the pack before it) and `qwen38-dflash2-drafter-w4a8`
(TP=2), or the same names with `-tp1` (TP=1), under `SABER_PACKS`:

```bash
tools/fetch_packs.sh 27b-macaq-w4a8-nari3       # TP=2 target + the W4A8-iu8 drafter (DRAFTER=fp8: the FP8 one)
tools/fetch_packs.sh 27b-macaq-w4a8-nari3-tp1   # the same for one card
tools/fetch_packs.sh 27b-macaq-w4a8             # the pre-NARI3 target (tools/serve_27b.sh --weights macaq-w4a8)
tools/serve_27b.sh                              # model id Qwen3.8-27B-MACaQ-W4A8-SABER; --tp 1, --drafter fp8
# or by hand, one TP folder only (PACKS = the SABER_PACKS directory the launcher reads):
hf download Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER --include 'tp1/*' --local-dir "$PACKS/.dl-w4a8"
mv "$PACKS/.dl-w4a8/tp1" "$PACKS/qwen38-27b-macaq-w4a8-nari3-tp1"
hf download Launch80/Qwen3.8-27B-DFlash2-Drafter-W4A8-SABER --include 'tp1/*' --local-dir "$PACKS/.dl-w4a8d"
mv "$PACKS/.dl-w4a8d/tp1" "$PACKS/qwen38-dflash2-drafter-w4a8-tp1"
#   (the launcher also needs .cache/quark27b.tokenizer.json: the target repo's tokenizer.json, the same file;
#   a download that keeps the repo's tp2/ or tp1/ folder serves with TIER=<folder>/tp2 DRAFT=<folder>/tp2)
```

Quality, engine top-5 KL vs BF16 (76 held-out 32k-token windows, paired bootstrap; the same
measurement as the MACaQ MXFP4 pack's table above):

| | W4A8-iu8 pack (the default) | MACaQ MXFP4 pack |
|---|--:|--:|
| top-5 KL, TP=2 | **0.02134** (-5.5 %, 95 % CI [-8.7, -2.0]) | 0.02258 |
| top-5 KL, TP=1 | **0.02065** (-9.4 %, 95 % CI [-13.3, -4.7]) | 0.02279 |
| top-1 agreement with BF16 (TP=2) | 94.22 % | 94.19 % |
| perplexity, TP=2 (BF16 4.879) | 4.901 | 4.910 |

GSM8K 488 of 500 (the MXFP4 pack 486-487 in the same runs) and the 32k / 120k needle tests pass. Speed at
TP=2 on two R9700s (262,144 context, 8 sequences, verify widths 1,5,8, the FP8 drafter on both sides, two
boots each, the same binary):

| | W4A8-iu8 pack | MACaQ MXFP4 pack |
|---|--:|--:|
| decode step, batch 1 / batch 8 | 21.6 / 29.3 ms | 22.9-23.0 / 31.1-31.3 ms |
| BetterBench `--quick` single stream | 229-231 tok/s | 222-225 tok/s |
| BetterBench `--quick` concurrency 8 | 640-644 tok/s | 606-614 tok/s |
| TTFT p50 (single) / update p99 | 38 ms / 22.5 ms | 47-48 ms / 23.8 ms |
| cold prefill 4k / 16k | 5,263-5,269 / 5,190-5,192 tok/s | 5,152-5,174 / 5,125-5,132 tok/s |

The W4A8-iu8 drafter on top of the W4A8 target (same binary, two boots each): batch-1 step -2.7 %, batch-1
decode +7.3 % (151-152 vs 140-141 tok/s), BetterBench single stream +2.9 %, accepted tokens per step +1.6 %
(95 % CI [-0.7, +4.0]); batch-8 step 28.9 vs 29.2-29.4 ms (the drafter's own batch-8 GEMM routing in this
tree), and the target's KL is unchanged (the drafter only proposes).
At TP=1 (one R9700, 32,768 context) the W4A8 target's step is 35.6 vs 37.2 ms (batch 1) and 46.4 vs 48.8 ms
(batch 8) against the MXFP4 pack; the W4A8 drafter adds +4.7 % batch-1 decode there, with accepted tokens per
step -0.4 % (95 % CI [-2.3, +1.4]). Greedy outputs with the W4A8 drafter are not byte-identical to the FP8
drafter's: the accepted-token schedule changes where the target's GDN state (stored f16) is rounded, which moves
near-tie tokens; the task scores are the same. The calibration and export tooling for these packs is not part of
this release; the packs are published ready-made, and `saber-packplan --macaq-had --macaq-iu8 presets.json:VARIANT`
plans such a pack's record set.

**One card (TP=1).** A pack is cut for one TP degree: its rows and columns are already sharded per
rank, so the TP=2 packs above (`rank0.pack` + `rank1.pack`) cannot be loaded on one card. Each Hugging
Face repo hosts the single-card packs as separate `-tp1` (or `tp1/`) folders, each with one `rank0.pack`
(`tools/fetch_packs.sh 27b-macaq-w4a8-nari3-tp1`, `27b-macaq-w4a8-tp1`, `27b-macaq-tp1`, `27b-tp1` or `27b-quark-tp1`). Then:

```bash
tools/serve_27b.sh --tp 1                                     # card 0 (the MACaQ W4A8-iu8 -tp1 packs)
DEVICE=1 tools/serve_27b.sh --tp 1 --no-build                 # or card 1 (container saber-27b-tp1-serve)
MAX_SEQS=4 MAX_CTX=65536 tools/serve_27b.sh --tp 1            # several users at once (they share the KV)
```

**The TP=1 defaults are one conversation at a time: `MAX_SEQS=1`, `MAX_CTX=131072`, decode batches
`1`** (the batches follow `MAX_SEQS`: the rungs of 1,2,4,8 up to it; the engine refuses a batch larger
than its sequences). Other requests queue. KV pool of the MACaQ MXFP4 TP=1 pair, measured at boot (one
R9700, the 2 GiB P2P pool carved out):

| context | sequences | KV tokens | after one full-length session |
|---|---|---|---|
| 131,072 (default) | 1 | 192,832 | 3,860 blocks (~62k tokens) spare for cached prefixes |
| 163,840 | 1 | 182,336 | 1,156 blocks spare |
| 176,128 | 1 | 178,400 | 142 blocks spare: the longest context that boots at 1 sequence |
| 180,224 | 1 | refused at boot | one sequence needs more blocks than the ledger leaves |
| 65,536 | 1 / 2 / 4 | 213,824 / 171,248 / 127,712 | |
| 32,768 / 16,384 | 4 | 127,904 / 147,552 | |

The sequence count is the lever (each sequence holds its own model state on the card); a shorter
context frees only the drafter's KV, which helps little until 16k. No long-prompt request has been
decoded at these contexts yet: the engine's boot admission check admits the session.

The measurements below are of the **NVFP4** TP=1 packs (`tools/fetch_packs.sh 27b-tp1`, `--weights nvfp4
--tp 1`: `qwen38-27b-nvfp4-devfinal-tp1-fp8head` 18.5 GB + `qwen38-dflash2-drafter-tp1-fp8head` 6.4 GB),
measured before MACaQ became the default; the MACaQ MXFP4 and Quark TP=1 packs are larger, so their KV pools
are smaller.

One card holds the 18.5 GB target pack and the 6.4 GB drafter pack, so the KV pool is far smaller than
TP=2's. Measured with the NVFP4 pair at `MAX_CTX=65536`, `MAX_SEQS=4`, decode batches `1,2,4` (the
TP=1 defaults before 2026-11-14; draft block 8 and the same verify widths as at TP=2): the pool held 10,548
blocks = 168,768 tokens, about 2.5 full-length sequences. Measured on one R9700 (card 0 at a 210 W cap;
ROCm 10.1 dev image; the optional 2 GiB P2P pool carved out of the card):

| TP=1, one R9700 | measured |
|---|---|
| Single-stream decode, 256 tokens, temperature 0 | 67 tok/s (prose) / 148 tok/s (code) / 231 tok/s (counting): the speculative drafter's acceptance sets the rate (card 1 at a 300 W cap: 68 / 152 / 237) |
| Max context per sequence | 65,536 by default; 131,072 and 163,840 also boot (a 145k-token prompt answered, prefill ~2,650 tok/s); 196,608 is refused at boot (one sequence would not fit the pool) |
| Max sequences | 4 by default; 8 boots and serves (`MAX_SEQS=8 BATCHES=1,2,4,8`: the GDN state doubles, the pool drops to 101,120 tokens) |
| VRAM | 29.5 GiB used at the served peak (31.5 GiB with the P2P pool), of 32 GiB |
| Images | `--vision lazy` and `--vision on` both work (`on` keeps the tower resident: the pool drops to 122k tokens, so keep `MAX_CTX` at 65,536 or below and `MAX_SEQS` at 4) |

Boot takes under 10 s with the packs in the page cache. The chat, streaming, 1k- and 2.6k-token prompts
and a 3-request burst were checked on both cards; no TP=1 BetterBench run, prefill sweep or long soak
has been done, and the speculative tree verify form is planned for TP=2 only (a TP=1 boot runs the
chain form and says so in its log). No single-card Flash-Next pack is hosted.

**The Quark AWQ MXFP4 27B.** `tools/fetch_packs.sh 27b-quark` downloads the target pack
(`qwen38-27b-quark-awq-mxfp4`, 20.8 GB), a DFlash2 drafter pack paired with this checkpoint's head
(`qwen38-dflash2-drafter-quarkhead`, 8.2 GB; the engine refuses a drafter whose head differs from the
target's, so the NVFP4 drafter cannot be used here) and the checkpoint's own tokenizer
(`.cache/quark27b.tokenizer.json`; the chat template is the same file as the NVFP4 model's). Then
`tools/serve_27b.sh --weights quark` serves it on two cards with the same
defaults as the NVFP4 27B (every flag and variable in "Flags and options" applies; `TIER`, `DRAFT`,
`TOKENIZER` and `CHAT_TEMPLATE` override the defaults it picks). **Numerics:** Saber runs this
checkpoint as W4A8: the MXFP4 weights exactly as AMD stores them (the pack re-lays them out, value-exact),
activations quantized to fp8 e4m3 per token, fp8 KV. The checkpoint was calibrated for MXFP4 activations
(W4A4) and bf16 KV; Saber has no bit-faithful W4A4 path, so results measure AMD's weights under Saber's
numerics, not a reproduction of AMD's evaluation. Measured speed is on the
[model card](https://huggingface.co/Launch80/Qwen3.8-27B-Quark-AWQ-MXFP4-SABER) (TP=2).
**One card:** `tools/fetch_packs.sh 27b-quark-tp1` + `tools/serve_27b.sh --weights quark --tp 1`
(packs `qwen38-27b-quark-awq-mxfp4-tp1` 19.8 GB + `qwen38-dflash2-drafter-quarkhead-tp1` 7.7 GB). The TP=1
packs were verified offline against the checkpoint and the TP=2 packs, but **a TP=1 boot of them has
not been measured yet**: whether the launcher's TP=1 defaults (131,072 context, 1 sequence) fit, and its
speed, are unknown. The target is 1.3 GB larger than the NVFP4 TP=1 pack, so the KV pool will be smaller.

<!-- QualityBench results for the Quark 27B are being collected; this section gets them when they are in. -->

**What a 27B download contains.** A target pack, the DFlash2 drafter pack paired with its head, and
the tokenizer and chat template, which `fetch_packs.sh` puts in `.cache/`. Nothing else is needed.

**What Flash-Next needs, and why it is bigger.** The Flash-Next pack is not self-contained: for the
embeddings, norms and router, and for the 102 GB per-layer-embedding (PLE) table, it points into the
original checkpoint's safetensors files and reads them in place.
**The default pack is MACaQ** (`qwen38-flashnext-macaq-tp2-trunk8`, 71.1 GB): the routed experts and the shared
expert in Saber's MACaQ int4 format (KL against bf16 about half of the MXFP4 experts'), served with the fused int4
back half (`--fn-experts-fmt auto`, the binary's default, reads the pack's expert tier as MACaQ; `--fn-macaq-prefill`
picks the prefill body). Its experts are in the pack, so `fetch_packs.sh flashnext` downloads only the 83 of the
checkpoint's 131 shards the pack reads (139.5 GB, at the checkpoint revision the pack was verified against; the
other 48 hold the MXFP4 experts): 210.6 GB in all. It checks the free space first, and any storage root works:
`SABER_NVME=/data/saber tools/fetch_packs.sh flashnext`, then `SABER_NVME=/data/saber tools/serve_flashnext.sh`.
The manifest's recorded checkpoint path (`/mnt/nvme/models/...`) is used as-is when it exists; otherwise the
engine rebases it under `$SABER_NVME` (or the directory above `saber-packs/`; `--fn-ckpt-dir DIR` overrides) and
reads `config.json`, `generation_config.json`, the chat template and the tokenizer from the pack's `base/` (boot
line `fnpaths:`). **The rollback** is the MXFP4-expert pack: `tools/fetch_packs.sh flashnext-mxfp4` downloads
`qwen38-flashnext-quark-trunk8` and the whole checkpoint (at the absolute path its manifest names,
`/mnt/nvme/models/Qwen3.8-Flash-Next-Quark-MXFP4`), and `FN_EXPERTS_FMT=mxfp4 tools/serve_flashnext.sh` serves
it. The checkpoint is AMD's, under its own license.

**Inkling 2 Mini.** `tools/fetch_packs.sh inkling` downloads [`Launch80/Inkling-2-Mini-NVFP4-SABER`](https://huggingface.co/Launch80/Inkling-2-Mini-NVFP4-SABER)
(20.73 GB) into `$SABER_NVME/saber-packs/inkling-2-mini-nvfp4`, and `tools/serve_inkling.sh` builds the binary and
serves it on two cards, or on one when the host has one GPU (`INK_TP=1|2` forces the layout, `DEVICE=<index>`
picks the card; `SABER_NVME=/data/saber` for another storage root; model id `Inkling-2-Mini`;
`tools/serve_inkling.sh stop` stops it). The pack is self-contained: the routed experts keep the source's native
NVFP4 (layers 0-19) and MXFP8 (layers 20-23) codes and scales, the attention projections and the LM head are int8
(`trunk8/`), the model's bundled block drafter is in `draft/`, and every non-expert tensor plus the config, tokenizer
and chat template are in `base/` (boot line `inkpaths: ... (the pack's own base/)`), so no checkpoint is downloaded.
**The drafter.** The same fetch puts [`Launch80/Inkling-2-Mini-DFlash2-SABER`](https://huggingface.co/Launch80/Inkling-2-Mini-DFlash2-SABER)
(1.3 GB: a DFlash2 block drafter, int8 layers, depth 7 with a confidence gate) beside the pack as
`inkling-2-mini-dflash2`; the engine finds it there and serves it by default (boot line `INK51 drafter: dflash2 (the
default) ...`): single stream +12.9 % and 8 concurrent +7.3 % over the bundled drafter on two cards (BetterBench
`--quick`), +66-79 % at a 32k context. Without that folder the bundled drafter serves; `--ink-drafter dspark`
picks it, `--ink-dflash2-path DIR` another drafter pack. **Long context:** decode attention splits the keys and the
verify rows share one pass over them (`--ink-p49 ks,rv4`, the default; byte-equal to the unsplit path up to 2,048
keys). At a 32k context with the drafter the shared verify pass adds +17-25 % decode over the split alone
(`--ink-p49 ks`), which itself added +7-29 % over no split (`--ink-p49 none`); short contexts are unchanged.
**Prefill:** the trunk re-tiles (`--ink-p58 all`), the MXFP8 64-row expert tile with the router and activation
quant fused (`--ink-p61 ab`) and the NVFP4 expert GEMM on a 64 x 256 tile with the next slab prefetched
(`--ink-p62 w`) are byte-equal to the earlier bodies; the cross-card prefill reduce sends a bf16 coded wire
(`--ink-p55 c16`, a numerics change whose decode KL sits inside the measured perturbation floor). All four are the
default (`none` is each one's rollback). Two cards, one sequence: 6,045 / 6,451 / 6,364 / 6,292 / 6,114 / 5,778
tok/s at 1k / 2k / 4k / 8k / 16k / 32k prompt tokens (TTFT 5.67 s at 32k), +2.3-3.1 % over `--ink-p62 none`.
Text only, 4,096 tokens a sequence by default (`--ink-serve-ctx` raises it), up to 8 sequences.
One download serves both layouts: the pack's `tp1/` folder (286 KB) is the one-card view of the same files
(`tools/pack/build_ink2_tp1.py`, checked by `tools/pack/check_ink2_tp1.py`). On one R9700 the weights take
20.21 GiB and 8 sequences of 16,384 tokens fit; measured (BetterBench `--quick`): single stream 98.4 tok/s,
8 concurrent 201.2 tok/s, prefill 3,280-3,708 tok/s from 1k to 16k tokens. Its decode-token KL against the
reference sits 1 % above the two-card envelope (first-token KL inside it).
The pack is a derivative of [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(Thinking Machines Lab), Apache-2.0 like the base model (its NOTICE lists the changes); use is also subject to the
base model's acceptable use policy. The repository is public: the download needs no login.

**The n-gram (PLE) table.** Flash-Next's per-layer-embedding table is the n-gram lookup behind every
token: 320,001,536 rows of 160 bf16 values (95.4 GiB, 128 shards, tensors named
`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_N.weight`). It is not a separate
download and not in the pack: it lives inside 33 of the checkpoint's 131 safetensors files, and the
pack's `ple/ple_index.json` maps each row to its file and byte offset. Each token reads 16 rows
(5,120 bytes) from the drive with `O_DIRECT`, so keep the checkpoint on a fast NVMe, which is where the
default path puts it. The location is fixed in two places, both absolute paths:
`manifest.json` (`checkpoint.dir`) and `ple/ple_index.json` (`sources.ckpt_bf16.checkpoint`). The
index also lists a first-party fp8 copy of the table (half the size), but it is off by default,
gated on a numerics check, and not part of the hosted files.

## The browser console

Prefer a dashboard? `saber ui` runs in front of the engine: open `http://127.0.0.1:8090/`, follow
the setup wizard (system check, model download, profile, network and keys, launch), and from then
on start, monitor, reconfigure and stop the engine from the browser, with live charts, a persistent
usage history and per-label API keys.

```bash
tools/serve_console.sh                              # build, then the console on 127.0.0.1:8090
tools/serve_27b.sh --ui --no-build                    # or: a launcher with the console in front (SABER_CONSOLE=1 still works)
tools/serve_27b.sh --ui --tp 1 --no-build               # the 27B on one card (the console's TP choice)
tools/serve_console.sh --mock                       # try it without GPUs
```

Clients can keep using the engine on `:8080`, or go through the console's `/v1` proxy on `:8090`
to have their requests and key labels recorded. A non-loopback bind needs an admin token
(`saber ui --gen-admin-token`). The terminal wizard (`tools/saber-setup`) and the console share
`~/.config/saber/config.toml`. Everything about it, including the HTTP API and the Grafana
dashboard (`tools/console/grafana-saber.json`), is in [`docs/CONSOLE.md`](docs/CONSOLE.md).

## Build packs yourself

Saber does not load checkpoints directly. It boots from a *pack* (`SBRPACK1`, one 4096-byte-aligned file
per GPU with a sha256 per record): the weights pre-arranged for its kernels (WMMA fragment order, scales
transposed, the tensor-parallel split, projections merged). The pack builders in `tools/pack/` turn the
original Hugging Face checkpoint into the same packs that are hosted. They run on the **CPU** (numpy, no
GPU, no ROCm needed at build time), inside the same dev container as the launchers (podman or docker),
through one entry point:

```bash
tools/build-image.sh                                     # once (the launchers need it anyway)
hf download amd/Qwen3.8-27B-Quark-AWQ-MXFP4 --local-dir ~/models/Qwen3.8-27B-Quark-AWQ-MXFP4

tools/build_packs.sh 27b-quark --checkpoint ~/models/Qwen3.8-27B-Quark-AWQ-MXFP4           # TP=2
tools/build_packs.sh 27b-quark --checkpoint ~/models/Qwen3.8-27B-Quark-AWQ-MXFP4 --tp 1    # one card
tools/build_packs.sh 27b-nvfp4 --checkpoint ~/models/Qwen3.8-27B-NVFP4 [--tp 1]   # unsloth/Qwen3.8-27B-NVFP4
tools/build_packs.sh --help                                                       # every option
```

Packs land in `$SABER_PACKS` (default `/mnt/nvme/saber-packs`) under the names the launchers use, or in
`--out DIR`. The first run builds the `saber-packplan` tool from this repo's crates (a few minutes). The
builder then asks `saber-packplan` for the record set (it is derived from the engine's own layer graph,
so the builder cannot invent a record), and writes the pack.

| Pack | Checkpoint | Disk for the pack | Time (12-core desktop CPU, 8 workers) |
|---|---|---|---|
| `27b-quark` | `amd/Qwen3.8-27B-Quark-AWQ-MXFP4` (19.8 GB) | 20.9 GB (TP=2), 19.9 GB (TP=1) | measured 187 s for TP=1 (8 workers), then a few minutes of self-check |
| `27b-nvfp4` | `unsloth/Qwen3.8-27B-NVFP4` (23.4 GB) | 19.6 GB (TP=2), 18.6 GB (TP=1) | a few minutes |
| `flashnext` (base pack only) | `amd/Qwen3.8-Flash-Next-Quark-MXFP4` (170 GB) | about 67 GB | not timed in this form |

The build refuses to start if the output's filesystem does not have the pack's size plus 2 GB free, if the
checkpoint directory is missing or incomplete, or if the output directory already holds files. Memory: up
to about 1.5 GB per worker (`--workers N`, default 8).

**The self-check** runs after every build (`--no-check` skips it; `tools/build_packs.sh check 27b-quark
--pack DIR --checkpoint DIR` runs it alone):

* `27b-quark`: every MXFP4 weight block of the pack, read back the way the engine reads it, must equal
  AMD Quark's own dequantization of the checkpoint's bytes **bit for bit** (`check_quark27b.py`; `--quick`
  checks a 32-op sample), `lm_head` must be the checkpoint's bf16 rows byte for byte and every KV scale
  1.0; a negative control (the checkpoint with each byte's nibbles swapped) must fail every record.
  A TP=1 build is also checked against the TP=2 pack when one sits beside it (`--tp2-pack DIR`):
  replicated records sha-equal, split records equal to rank 0 followed by rank 1.
* `27b-nvfp4`: NVFP4 to MXFP4 is a requantization, so there is no independent oracle for the weights;
  the fp8 head is checked byte for byte against the checkpoint (`check_fp8_head.py`). Compare with the
  hosted pack's manifest (below) for the full check.
* Any pack, against the hosted one, without downloading it: fetch only its `manifest.json` (about
  1 MB) and pass `--reference`:

  ```bash
  hf download Launch80/Qwen3.8-27B-Quark-AWQ-MXFP4-SABER qwen38-27b-quark-awq-mxfp4-tp1/manifest.json --local-dir ref
  tools/build_packs.sh 27b-quark --checkpoint ... --tp 1 --reference ref/qwen38-27b-quark-awq-mxfp4-tp1/manifest.json
  ```

  `check_manifest.py` compares the tier id (the checkpoint's headers and config/tokenizer files), the
  plan hash, the record table and every record's sha256. **PASS means the pack's payload is
  byte-identical to the hosted pack.** Only the build time stamped in the headers differs; pass the
  reference's `built_unix` as `--build-unix N` to reproduce the rank files byte for byte too. (The
  checkpoint directory's name is part of the tier id; the container mounts it under the upstream name,
  so a renamed download still matches. With `--host` keep the upstream name.)

**The MACaQ packs are not built by `build_packs.sh`.** Their weights come from a calibration run against the
BF16 checkpoint (the per-channel scales, the Hadamard-basis MXFP4 or int4 codes and the W8 promotions) whose
tooling is not part of this release; the packs are published ready-made on Hugging Face
([W4A8-iu8](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-W4A8-SABER),
[MXFP4](https://huggingface.co/Launch80/Qwen3.8-27B-MACaQ-MXFP4-SABER)). The engine side is all here: `saber-packplan --macaq-had --macaq-w8 presets.json:VARIANT` plans
such a pack's record set, and the engine serves any pack that carries those records.

A PASS from the self-check means the pack carries the checkpoint's weights as the engine expects them; it
does not test the engine. The final check is a boot (`tools/serve_27b.sh`).

**The drafter.** The DFlash2 drafter pack carries the target's head. The hosted
`qwen38-dflash2-drafter-quarkhead[-tp1]` packs already match a `27b-quark` pack you build (the head is the
checkpoint's own, so it is the same bytes). `tools/build_packs.sh 27b-quark-drafter --drafter-pack DIR
--target-pack DIR` re-pairs a drafter pack with a target's bf16 head (`drafter_head_pair.py`), but it needs a
drafter pack with a **bf16** head as its source, which is not hosted; building the drafter pack itself from
the DFlash2 checkpoint is not part of this release. For the NVFP4 27B use the hosted drafter.

**Flash-Next.** `tools/build_packs.sh flashnext --checkpoint DIR` builds the EP=2 **base** pack
(`qwen38-flashnext-quark-ep2`): the routed experts as an expert tier (Quark's 4-bit values and scales
byte-copied, verified against Quark's dequant per expert during the build, with negative controls), the
dense records (written where transformed, otherwise referenced in place in the checkpoint), the PLE
index, the loader aliases and the MXFP4 MTP experts; then `check_flashnext_pack.py` re-checks it. The
pack references the checkpoint by absolute path, so keep the checkpoint where it was at build time.
The served pack (`qwen38-flashnext-quark-trunk8`) adds pieces this release does not rebuild for you:
`saber flashnext-pack --pack DIR --trunk w8` (the fp8 trunk), `--hc8`, `--experts tp2` and `--vision bf16`
are in the `saber` binary and run on the CPU, but the served pack also carries files captured from
running the model on the GPUs (`kv_scales.json`, the fp8 KV calibration; `profile/route_profile.json`
and `profile/lazy_runs.rank*.json`, captured expert-routing traffic), which no checkpoint contains. Copy
those small files from the hosted pack, or serve the hosted pack. The Flash-Next builder has been run
here only as a dry run; the end-to-end build in this form has not been run.

**What cannot be packed.** Only these two architectures are implemented: Qwen3.8-27B (dense, with the
DFlash2 drafter) and Qwen3.8 Flash-Next (MoE). The engine, kernels and plans are written for those layer
graphs. Another model family (Llama, Mistral, another Qwen) is not a repack: it needs a new model
definition in `crates/saber-model` and new kernel tuning rules. Another quantization of the same 27B is
packable if it is NVFP4 (`weight_packed` + e4m3 scales), per-channel fp8 or bf16, or OCP MXFP4 (U8
`weight` + U8 e8m0 `weight_scale`, group 32); `build_packs.sh` refuses anything else.

The server listens on port 8080 and exposes `/v1/models`, `/v1/chat/completions`,
`/v1/completions` and `/metrics`. Only one server runs at a time; they share the cards.

## Flags and options

Both launchers take their own flags first, then pass everything else straight to `saber`.

### 27B: `tools/serve_27b.sh [flags]` (model id `Qwen3.8-27B-MACaQ-W4A8-SABER`; `Qwen3.8-27B-MACaQ-MXFP4-SABER` for `--weights macaq`, `Qwen3.8` for `--weights nvfp4` / `quark`)

| Flag | What it does |
|---|---|
| `--no-build` | Skip the `cargo build`; reuse `.cache/target-container/release/saber`. Use this for every boot after the first (a build takes about two minutes). |
| `--weights macaq-w4a8-nari3\|macaq-w4a8\|macaq\|quark\|nvfp4` | Which 27B packs: `macaq-w4a8-nari3` (the default, also spelled `nari3`: the NARI3 MACaQ W4A8-iu8 packs, `tools/fetch_packs.sh 27b-macaq-w4a8-nari3`), `macaq-w4a8` (the W4A8-iu8 packs before the NARI3 re-calibration, `27b-macaq-w4a8`; same drafter, same model id), `macaq` (the MACaQ MXFP4 packs, the previous default, `27b-macaq`; `macaq-mxfp4` is the same; model id `Qwen3.8-27B-MACaQ-MXFP4-SABER`), `quark` (the Quark AWQ MXFP4 packs, `27b-quark`) or `nvfp4` (the NVFP4 packs, `27b`). |
| `--drafter w4a8\|fp8` | With `macaq-w4a8-nari3` or `macaq-w4a8`: the W4A8-iu8 drafter (the default) or the FP8 one (`DRAFTER=fp8 tools/fetch_packs.sh 27b-macaq-w4a8-nari3`). `macaq` and `quark` use the FP8 drafter (`fp8` is accepted, `w4a8` refused); `nvfp4` has no choice. `DRAFTER=...` does the same. |
| `--tp 1` | Serve on ONE card (TP=1) from the `-tp1` packs of the chosen weights (`tools/fetch_packs.sh 27b-macaq-w4a8-nari3-tp1` for the default), on HIP device `DEVICE` (default 0), container `saber-27b-tp1-serve`. `TP=1` in the environment does the same; `--tp 2` (the default) is the two-card server. See "One card (TP=1)". |
| `--vision` | Accept images (`image_url` parts). Same as `--vision lazy`: the vision tower lives in pinned host RAM and streams through the idle prefill arena per image. No VRAM is billed and the full 262k context stays, at about +30 ms per image. |
| `--vision on` | Keep the tower resident (about 1.9 GiB a rank). Needs `MAX_CTX=131072`. |
| `--vision off` | Text only (the default). |
| `--vision-max-patches N` | Largest image, in patches, the resident tower is sized for. |
| `--enable-prefix-caching on\|off` | Cache finished prompts, so a returning conversation prefills only its new tail. Default `on`. |
| `--warm-prompts FILE` | Prefill the system prompt(s) in `FILE` at boot and report ready only when done. |
| `--engine-gdn-scan split` | The previous prefill GDN chunk scan (split-and-clamped gates). The default `exact` computes every gate as a difference of chunk cumsums (-0.0065 nats top-5 KL vs BF16, same speed). |
| `--tool-call-parser NAME` / `--reasoning-parser NAME` | Tool-call and reasoning-block parsing. Default `qwen3_coder` and `qwen3`. |
| `stop` | Stop the server container: whichever 27B server (TP=2 or TP=1) is running. `--tp 1 stop` stops only the TP=1 one. |

Environment variables (put them before the command):

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8080` | Listen port |
| `MAX_CTX` | `262144` (TP=1: `131072`) | Context per sequence; lower it for more concurrent sessions or `--vision on` |
| `MAX_SEQS` | `8` (TP=1: `1`) | Concurrent sequences |
| `BATCHES` | `1,2,3,4,8` (TP=1: the rungs of `1,2,4,8` up to `MAX_SEQS`) | Captured decode batch sizes |
| `DEVICE` | `0` | TP=1 only: the one HIP device to serve on (the container sees only that card) |
| `HIP_DEVICES` | `0,1` | TP=2 only: the two HIP devices |
| `WIDTHS` | `1,5,8` (nvfp4 / quark: `1,8`) | Speculative verify widths |
| `DRAFT_BLOCK` | `8` | Drafter block size (`4` halves the GDN slots) |
| `MODEL` | `Qwen3.8-27B-MACaQ-W4A8-SABER` (macaq: `Qwen3.8-27B-MACaQ-MXFP4-SABER`; nvfp4 / quark: `Qwen3.8`) | Served model id |
| `WEIGHTS` | `macaq-w4a8` | `macaq` / `quark` / `nvfp4` = the other packs (same as `--weights ...`) |
| `DRAFTER` | `w4a8` (with `macaq-w4a8`) | `fp8` = the FP8 drafter beside the W4A8 target |
| `TIER` / `DRAFT` | by `WEIGHTS` and `--tp` | Target / drafter pack folder names under `SABER_PACKS` (default: `qwen38-27b-macaq-w4a8-nari3`, `qwen38-dflash2-drafter-w4a8`, `-tp1` at TP=1) |
| `TOKENIZER` / `CHAT_TEMPLATE` | `.cache/quark27b.tokenizer.json` (nvfp4: `.cache/template_corpus.tokenizer.json`) / `.cache/template_corpus.jinja` | As paths the container sees (`/work/...` = the repo) |
| `SABER_PACKS` | `/mnt/nvme/saber-packs` | Where the weight packs live |
| `SABER_SHARED` | `~/saber-cache` | Scratch and logs shared between runs |
| `SABER_IMAGE` | `localhost/saber-dev:latest` | The dev image |
| `SABER_CONTAINER` | autodetect | `podman` or `docker` |
| `CNAME` | `saber-27b-serve` (TP=1: `saber-27b-tp1-serve`) | Container name |

### Flash-Next: `tools/serve_flashnext.sh [flags]` (model id `Qwen3.8-Flash-Next`)

| Flag | What it does |
|---|---|
| `--no-build` | Reuse the last release build, as above. |
| `--fn-vision [lazy\|on\|off]` | Images. `lazy` (the default boot) loads the tower on the first image request and unloads it after 300 s idle. `off` is text only. Image prompts are prefix-cached by content hash (`--fn-image-cache`, on by default), and oversized images are downscaled, not refused. |
| `--fn-thinking off` | Do not think by default (a request can still set `enable_thinking`). Default `on`. |
| `--fn-max-ctx N` | Context limit; the default boot serves 262,144. |
| `--fn-prefix-tree off` | Disable the tiered prefix cache (on by default). |
| `--warm-prompts FILE` | As above. |
| `--record-routes` | Record expert routes from your traffic under `$SABER_NVME/saber-kv/routes/` (see the script header for the rebuild step). |
| `stop` | Stop the server container. |

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8080` | Listen port |
| `SABER_NVME` | `/mnt/nvme` | Parent of `models/`, `saber-packs/`, `saber-kv/` |
| `PACK` | `$SABER_NVME/saber-packs/qwen38-flashnext-macaq-tp2-trunk8` | Weight pack (with `FN_EXPERTS_FMT=mxfp4`: `qwen38-flashnext-quark-ep2-trunk8` if present, else `qwen38-flashnext-quark-trunk8`) |
| `FN_EXPERTS_FMT` | `auto` | the expert format: `auto` reads the pack's tier (MACaQ for the default pack); `mxfp4` = the rollback (the MXFP4 pack, `--fn-experts-fmt mxfp4`) |
| `FN_TRUNK` | `w8-hc8-head` | `w8`, `w8-hc8` or `bf16` select slower, higher-precision trunks |
| `FN_KV` | `fp8` | `bf16` for a bf16 KV cache |
| `FN_EXPERTS` | `tp2` | `ep` for expert parallelism |
| `FN_AGENT_DEFAULTS` | `1` | `0` drops the agent-load tuning flags (lazy KV, bigger prefix tree, prefill yield) |
| `GPU_MAX_HW_QUEUES` | `3` | ROCm hardware queues per process |

Every other `saber engine` flag goes after the launcher's own; `saber engine --help` lists them.

### Images

```bash
tools/serve_27b.sh --no-build --vision          # or: tools/serve_flashnext.sh --no-build
```

```bash
IMG=$(base64 -w0 photo.jpg)
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "Qwen3.8-27B-MACaQ-W4A8-SABER",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}}
  ]}],
  "max_tokens": 200
}'
```

Without a vision flag the 27B refuses an image part by name.

### Everyday commands

| Task | Command |
|---|---|
| Stop the server (and the console, if it runs; `--keep-console` keeps it) | `tools/serve_27b.sh stop` |
| Reuse the last build | `tools/serve_27b.sh --no-build` |
| Another port | `PORT=8100 tools/serve_27b.sh ...` |
| Smaller context | `MAX_CTX=65536 tools/serve_27b.sh ...` |
| One card | `tools/serve_27b.sh --tp 1` (card 1: `DEVICE=1 tools/serve_27b.sh --tp 1`) |
| Logs | `podman logs -f saber-27b-serve` (or `docker logs -f ...`) |
| Exit code of a dead server | `podman wait saber-27b-serve` |
| Flash-Next | `tools/serve_flashnext.sh` |
| The browser console in front | `tools/serve_27b.sh --ui` or `tools/serve_console.sh` |

### Troubleshooting

| You see | Cause |
|---|---|
| `missing pack ...` / `missing .cache/template_corpus...` | A step in "Get running" was skipped; the message names the file. |
| `port 8080 is already in use` | Another server is up; stop it or set `PORT`. |
| `another saber server or an agent hold holds the cards` | A `saber-*` container is running; `ps` it and stop it. |
| `container ... holds HIP device N` (TP=1) | A running `saber-*` container already uses that card; stop it or pick another `DEVICE`. |
| `... is a TP=2 pack (it has rank1.pack)` | TP=1 needs the single-card packs: `tools/fetch_packs.sh 27b-macaq-w4a8-nari3-tp1` (or `27b-macaq-w4a8-tp1` / `27b-macaq-tp1` / `27b-tp1` / `27b-quark-tp1`). |
| Exit code **86**, last log line `saber: FATAL rank R: <reason>` | A rank failed. The server exits, answers queued requests 503 and frees both cards within 10 s. |
| `permission denied` on `/dev/kfd` | Add yourself to `video` and `render`, log in again. Under docker, check the printed `--group-add` gids. |
| `neither podman nor docker is installed` | Install one, or set `SABER_CONTAINER`. |

## Optional: SSD to VRAM peer-to-peer

Stock `amdgpu` cannot be the target of an NVMe read, so everything loaded from the drive
reaches VRAM through host RAM and costs host memory bandwidth twice. `tools/kernel/fn71/`
carries a patch that adds `amdgpu.p2pmem_mb=N`: N MiB of each card's VRAM is registered at boot
as a PCI P2PDMA pool, so the drive writes it directly and the GPU reads the same bytes.
Measured on the R9700s: 9.5 to 10.7 GB/s drive to VRAM, byte-equal, with host memory bandwidth
untouched (a CPU stream keeps 51.7 of 52 GB/s, against 32.4 beside the bounce copy).

- It needs a custom kernel build (`CONFIG_PCI_P2PDMA`, tested on 7.1.3) and a reboot:
  `sudo FN71_P2PMEM_MB=2048 bash tools/kernel/fn71/install.sh`. To turn it off, boot with
  `amdgpu.p2pmem_mb=0`.
- Cost: the pool is carved out of VRAM (2 GiB a card at 2048). Both servers subtract it from their
  budgets on their own.
- Nothing requires it. `saber_hsa::NvmeVram` uses the pool route when it exists and falls back to
  the bounce copy otherwise. It speeds up loads and reloads; the decode step path does not read
  from the drive.

## Native host builds

This fork also has direct host launchers; they do not use Docker or Podman. They need Rust, a ROCm 7.x runtime (default `/opt/rocm`, override with `ROCM_PATH`), and the shipped `prebuilt/gfx1201` code objects.

```bash
cargo build --release -p saber-cli
./target/release/saber --help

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
```

The native launchers build by default when `--no-build` is absent, accept the same engine options and environment defaults as their container counterparts, and run in the foreground (stop with Ctrl-C). For 27B TP=1, select the card with `DEVICE=1`; for TP=2, use `HIP_DEVICES=0,1`. Flash-Next uses `SABER_NVME` as the parent of `models/`, `saber-packs/`, and `saber-kv/`; on this checkout it is `/srv/models/saber-models`. Its checkpoint paths in `manifest.json` and `ple/ple_index.json` must name that same location; `serve_flashnext_native.sh` raises `ulimit -Sn 65536` for 131-shard checkpoints and under `FN_AGENT_DEFAULTS=1` defaults to assistant-boundary prefix-tree cuts (`--fn-prefix-tree-cuts asst`), drive-cache key isolation, and the trailing-system chat template. DaisyRose's native launcher defaults to 262,144 context, `SPEC_TREE=ancestor9` (greedy and sampled), deferred drafter store, `SABER_IU8_KS_TARGET=32`, and bit-exact P27-1d split prefill AllReduce overlap. Inkling's self-contained pack is selected with `INK_PACK`; its native launcher defaults to loopback, 262,144 context tokens and one sequence, with overrides through `HOST`, `MAX_CTX` and `MAX_SEQS`. Its Inkling reasoning/tool parser and prefix-cache usage telemetry are enabled in the server; caching itself remains a launcher option. Extra overrides include `SABER_BIN`, `SABER_PACKS`, `SABER_SHARED`, `HIP_LIB`, `HSA_LIB`, `TOKENIZER`, and `CHAT_TEMPLATE`. Make sure the selected cards are free first: the launchers do not stop JayNet or other GPU workloads.

This fork also serves **Occamy 1.0** natively on TP=2 via `tools/serve_occamy_native.sh`. The recommended path builds self-contained **MXFP4 W4A8** target (`saber occamy-w4a8-pack`, 17.97 GiB) and **W4A8-MTP** draft (`saber occamy-mtp-w4a8-pack`, 430 MiB) packs and serves them with `OCCAMY_W4A8_PACK`, `OCCAMY_MTP`, and `SPEC_DEPTH=2` at up to 262,144 tokens, using zero-rollback multi-row GDN and causal Attention verify, batched seam sampling, HIP-Graph capture for verify and draft passes (`--no-capture` opt-out), multi-split (`splits=64`) KV decode attention, and device-resident prefix caching with `cached_tokens` telemetry. The legacy four-directory FP8-expert / BF16-dense path (`OCCAMY_FP8`, `OCCAMY_LAYERS`, `OCCAMY_GLOBALS`, `OCCAMY_CHECKPOINT`) remains supported as a fallback. See `STARTSTOP.md` for commands and `occamy-conversion.md` for implementation history.

## Develop

```bash
tools/dev.sh cargo test -p saber-plan        # any crate, inside the dev image
tools/dev.sh cargo build --release -p saber-cli
cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings
```

Upstream's `tools/dev.sh` and `tools/hipcc.sh` use podman or docker; the native 27B launcher above does not. Host `cargo` is fine for pure-Rust unit tests and the native build. Compile a kernel in the container with `tools/hipcc.sh crates/saber-kernels/hip/<k>.hip out.hsaco`, or natively with `/opt/rocm/bin/hipcc --genco --offload-arch=gfx1201 -O3 kernel.hip -o kernel.hsaco`.
`saber --help` lists the CLI: `serve`, `engine` (one-prompt gate with ms/step), `probe`, `gate`,
`explain` and the per-feature gates.
The console's browser app lives in `ui/src`; `tools/console/build_ui.sh` rebuilds `ui/dist` (a
pinned, checksummed Node inside the dev image, no GPU) and the result is committed, so a plain
`cargo build` needs no Node.

## Reproducing the code objects

`prebuilt/gfx1201/` holds 150 compiled GPU code objects. Each has a manifest next to it recording the
source file, its sha256, the compiler flags, a build hash (sha256 of the preprocessed source plus
flags) and the object's own sha256. The sources are in `crates/saber-kernels/hip`.

**Two ROCm toolchains built them**, both AMD "TheRock" builds. Each object records its compiler in
the file; `tools/verify_prebuilt.py --table` lists it per object.

| Objects | ROCm | TheRock commit | LLVM (`ROCm/llvm-project`) | Patches on LLVM |
|---|---|---|---|---|
| 98 | 10.1.0rc3 (HIP 7.16.26385) | `b324869fb311` | `d6f6cb69` (clang 24.0.0git) | none |
| 52 | 7.14.0rc3 (HIP 7.14.60850) | `418cd5f63abb` | `46fcb339` (clang 23.0.0git) | 2 TheRock patches, both `hipcc` driver path handling (Windows include path, `HIP_PATH` precedence); the clang string carries `+PATCHED:` for them |

Saber applies no patches to LLVM. The container image from `tools/build-image.sh` uses the public
ROCm 7.2.4 image, whose compiler (clang 22) emits different code, so it will not reproduce these
objects. To check them you need the matching toolchain:

```bash
# rebuild with a toolchain that has the right ROCm (SABER_IMAGE names the image tools/hipcc.sh uses)
SABER_IMAGE=<image with that ROCm> cargo run -p saber-kernels --bin saber-kbuild -- --out /abs/path/inside/repo/rebuilt
tools/verify_prebuilt.py --rebuilt /abs/path/inside/repo/rebuilt
```

**Compare the machine code, not the files.** Two builds of one source with one compiler differ in
the dynamic symbol-table sections, so file hashes never match. `verify_prebuilt.py` compares `.text`,
`.rodata` and the register limits, and only against a rebuild by the same compiler. When we ran it,
every shipped object matched: 64 of 64 on ROCm 10.1 and 52 of 52 on ROCm 7.14, none different (the five
MACaQ objects added since, all ROCm 10.1, were checked the same way: 5 of 5; so were the six W4A8-iu8 objects
`macaq_iu8`, `macaq_iu8f`, `mxfp4_hadi8`, `attn_glue_hadi8`, `saber_ar_hadi8` and `dflash_hadi8`: 6 of 6). The 29
objects added with the MACaQ Flash-Next experts (`moe_macfn3`, `moe_macfn7`, `moe_macfn9`) and the Inkling 2 path
(`ink_*`) are ROCm 10.1 builds.

The MXFP4 GEMM sources were derived from `tools/reference/ref_mxfp4_fp8.hip` by
`tools/gen_hip_sources.py`. The committed `.hip` files are the inputs that were compiled, not the
generator output: they have been renamed since, and the generator no longer reproduces every file
(its header says which). Its reference differs from the one the file headers record by one comment and an identifier-prefix rename (the generator was renamed to match).

Two MACaQ sources are derived and reproducible: `tools/gen_macaq_w8pt.py --check` (the per-token-scale
W8A8 bodies, from the Flash-Next W8 sources) and `tools/gen_arnq_had.py --check` (the Hadamard twin of the
decode GEMM's reduce epilogue) regenerate them exactly. The W4A8-iu8 path adds two more:
`tools/gen_macaq_iu8.py --check` (the per-token int8 twins of the Hadamard producers, from their had32 sources)
and `tools/gen_macaq_iu8f.py --check` (the fused decode pair, the reduce-epilogue row and the prefill band tiles,
sliced from `macaq_iu8.hip` and the had32 sources). The MACaQ Flash-Next experts add
`tools/gen_macfn7_back.py --check` (the fused int4 back half, from `moe_macfn3.hip` and `moe_grouped_far.hip`) and
`tools/gen_macfn9_pf.py --check` (the wide-chunk prefill body, from `moe_macfn3.hip`).

## Layout

| Path | What |
|---|---|
| `crates/saber-cli` | the `saber` binary |
| `models.toml`, `docs/MODELS.md` | the model registry `saber models` and `saber serve --model` read, and its schema |
| `crates/saber-engine`, `-exec`, `-plan`, `-sched` | engine, execution graphs, launch plan, scheduler |
| `crates/saber-serve` | the OpenAI HTTP plane |
| `crates/saber-console`, `ui/` | `saber ui`, the browser console (the SPA's source; `ui/dist` is the committed build) |
| `crates/saber-kernels`, `prebuilt/gfx1201` | HIP kernel sources and their compiled code objects with manifests |
| `crates/saber-mem`, `-model` | weight packs and the model graph |
| `tools/build_packs.sh`, `tools/pack/` | the pack builders and their self-checks |
| `tools/` | launchers, the setup wizard, kernel generators and their MXFP4 reference, `verify_prebuilt.py`, the optional kernel patch |

## License

Saber is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 GGZ14. If you redistribute it
or a fork, keep the [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) files with it: the Apache License
requires the `NOTICE` attribution to be carried into your distribution.

Two things in this repository are not covered by that license. `tools/kernel/fn71/` holds a patch to the
Linux kernel, which is under the kernel's own license (GPL-2.0). The model weights the launchers download
(Qwen3.8 and AMD's Flash-Next checkpoint) keep their own licenses.
