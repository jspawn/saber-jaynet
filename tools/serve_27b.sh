#!/usr/bin/env bash
# Boot Saber's served Qwen3.8-27B for a client to point at. The default weights are the MACaQ W4A8-iu8
# NARI3 pack (qwen38-27b-macaq-w4a8-nari3, Launch80/Qwen3.8-27B-MACaQ-W4A8-NARI3-SABER: the W4A8-iu8 pack with
# its int4 codes re-calibrated on a mixed agent + general masked Hessian and its scales / norms tuned by masked
# KL on agent traces; same format, same size, same kernels as qwen38-27b-macaq-w4a8: every decoder linear an int8-WMMA GEMM over per-row int4 weights, 19
# per-row int8 W8 ops and per-token int8 activations, all driven by the pack -- the boot log says
# `macaqiu8 rank R: macaq_iu8/1 ...`), the W4A8-iu8 DFlash2 drafter (qwen38-dflash2-drafter-w4a8, boot line
# `macaqiu8d`), verify widths 1,5,8, TP=2, model id Qwen3.8-27B-MACaQ-W4A8-SABER; packs from
# `tools/fetch_packs.sh 27b-macaq-w4a8-nari3`. ROLLBACK (one flag): `--weights macaq-w4a8` = the W4A8-iu8 pack
# before the re-calibration (`tools/fetch_packs.sh 27b-macaq-w4a8`), same drafter, same model id. Needs an engine with the iu8 arm (this tree); an engine without it
# refuses the pack at upload.
#
#   tools/serve_27b.sh              # build the release binary in the dev image, then serve on :8080
#   tools/serve_27b.sh --no-build   # reuse the last container build
#   tools/serve_27b.sh stop         # stop the Saber console if one runs (it stops its own engine), then the server container (whichever of TP=2 / TP=1 is running)
#   tools/serve_27b.sh stop --keep-console   # stop the engine container only; the console stays up
#   tools/serve_27b.sh --ui [--no-build]     # the browser console in front on :8090 (== SABER_CONSOLE=1; docs/CONSOLE.md; add --no-auth for an open console)
#   tools/serve_27b.sh --tp 1 [--no-build]   # ONE card (TP=1; or TP=1 in the environment): the -tp1 packs of
#     the chosen weights (`tools/fetch_packs.sh 27b-macaq-w4a8-nari3-tp1` for the default), on HIP device DEVICE (default 0), container
#     saber-27b-tp1-serve; defaults MAX_CTX 131072, MAX_SEQS 1 (one conversation at a time, up to ~128k tokens;
#     other requests queue), BATCHES = the rungs of 1,2,4,8 up to MAX_SEQS (every env knob below still
#     overrides). MAX_SEQS=2 or 4 serves several at once (they share the KV: ~171k / ~127k tokens at
#     MAX_CTX=65536); one card boots up to ~176k context at 1 sequence (163840 leaves ~1.1k spare blocks). `--tp 1 stop` stops only the TP=1 container. TP=2 (`--tp 2`) is the default.
#   tools/serve_27b.sh --weights macaq-w4a8-nari3|macaq-w4a8|macaq|quark|nvfp4 [--drafter w4a8|fp8] [--tp 1] ...   # which 27B
#     weights (WEIGHTS=... in the environment does the same). macaq-w4a8-nari3 (also spelled nari3; the default):
#     the NARI3 W4A8-iu8 pack above; macaq-w4a8: the W4A8-iu8 pack before it (qwen38-27b-macaq-w4a8[-tp1]). Both
#     take the W4A8-iu8 drafter, or with `--drafter fp8` (DRAFTER=fp8) the FP8 DFlash2 drafter
#     (qwen38-dflash2-drafter-fp8[-tp1], `DRAFTER=fp8 tools/fetch_packs.sh 27b-macaq-w4a8-nari3[-tp1]`).
#     macaq (also spelled macaq-mxfp4; the default before the W4A8-iu8 pack): the MACaQ MXFP4 pack
#     (qwen38-27b-macaq7-bc3[-tp1]: a block-32 Hadamard before every W4A8 GEMM + 19 W8 promotions, boot log
#     `macaqhad ON` / `macaqw8 19`), model id Qwen3.8-27B-MACaQ-MXFP4-SABER, widths 1,5,8, `tools/fetch_packs.sh
#     27b-macaq[-tp1]`. quark: amd/Qwen3.8-27B-Quark-AWQ-MXFP4 as published (qwen38-27b-quark-awq-mxfp4[-tp1],
#     `tools/fetch_packs.sh 27b-quark[-tp1]` or tools/build_packs.sh). macaq and quark use the FP8
#     qwen38-dflash2-drafter-quarkhead[-tp1] drafter (`--drafter fp8` names it; the W4A8-iu8 drafter is paired
#     with the W4A8 weights only). All three use the Quark checkpoint's own tokenizer (.cache/quark27b.tokenizer.json).
#     nvfp4: the NVFP4->MXFP4 devfinal pack + fp8-head drafter (`tools/fetch_packs.sh 27b[-tp1]`), model id
#     Qwen3.8, widths 1,8. TIER / DRAFT / MODEL / TOKENIZER / CHAT_TEMPLATE override any of them (TIER / DRAFT:
#     folder names under SABER_PACKS, e.g. TIER=qwen38-27b-macaq-w4a8/tp2 for a by-hand download that kept the
#     Hugging Face repo's tp2/ folder; the others: paths as the container sees them).
#   SERVE_PREFIX="/opt/rocm/bin/rocprofv3 --kernel-trace -f csv -d DIR --" tools/serve_27b.sh ...   # CMP27D: a DIAGNOSTIC tool wrapped around `saber serve` (both ranks)
#   PORT=8100 MAX_CTX=16384 WIDTHS=1,5,8 tools/serve_27b.sh ...   # port / per-sequence context (default 262144) / verify-width ladder (default 1,5,8; 1,8 for --weights nvfp4 / quark)
#   DRAFT_BLOCK=4 WIDTHS=1,4 tools/serve_27b.sh ...   # P27-7: the drafter's block (default 8; 4 = the priced option, GDN slots 65 -> 33)
#   VISION (P27-11, 2026-10-07): `--vision` = `--vision lazy` -- the tower streams from pinned host RAM through the
#   idle prefill arena per image (no VRAM billed, the full 262k KV pool: 47,335 blocks a rank; images up to
#   16,384 patches, ~+30 ms a rank per image). `--vision on` = the resident tower (~1.9 GiB a rank; needs
#   MAX_CTX=131072 beside the width-8 verify arenas).
#   KV (P27-6, default since 2026-10-05): the drafter's KV is paged by admission -> at 262,144 the pool is
#   47,335 blocks = 757,360 tokens a rank (2 x 262k sessions); `--engine-draft-kv dense` = the control (21,169 = 338,704).
#   LEDGER (P27-7, default since 2026-10-07): `--engine-ledger lean` replaces --engine-budget-mib / headroom with
#   31,824 / 848 MiB -> 51,906 blocks = 830,496 tokens a rank (3 x 262k); `--engine-ledger today` = the control.
#
#   tools/serve_27b.sh --no-build --warm-prompts ~/pi-system.txt   # FN66: prefill your system prompt(s)
#     once at boot (prefix caching turns on); see docs/HOWTO-SERVE.md "Warm prompts"
# Extra arguments after the subcommand are passed to `saber serve`. OpenAI-compatible: /v1/models,
# /v1/chat/completions, /v1/completions; model id Qwen3.8-27B-MACaQ-W4A8-SABER (MODEL=...; Qwen3.8-27B-MACaQ-MXFP4-SABER for
# --weights macaq, Qwen3.8 for --weights nvfp4 / quark). Logs: podman logs -f saber-27b-serve (or docker logs ...). Docker works too: SABER_CONTAINER=docker.
set -uo pipefail
REPO=${SABER_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}   # SABER_REPO: a hold run from a worktree serves from the main checkout's .cache
. "$REPO/tools/lib/container.sh"   # CTR = podman or docker (SABER_CONTAINER=docker to force)
IMG=${SABER_IMAGE:-localhost/saber-dev:latest}
SHARED=${SABER_SHARED:-$HOME/saber-cache}
# The launcher's own leading words, in any order: `--tp 1|2`, `--no-build`, `--ui`, `stop`, `--keep-console`.
TP_GIVEN=${TP:+env}
TP=${TP:-2}
WEIGHTS=${WEIGHTS:-macaq-w4a8-nari3}
DRAFTER=${DRAFTER:-}
BUILD=1
STOP=0
KEEP_CONSOLE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tp) TP=${2:-}; TP_GIVEN=flag; shift; [ $# -gt 0 ] && shift ;;
    --tp=*) TP=${1#*=}; TP_GIVEN=flag; shift ;;
    --no-build) BUILD=0; shift ;;
    --weights) WEIGHTS=${2:-}; shift; [ $# -gt 0 ] && shift ;;
    --weights=*) WEIGHTS=${1#*=}; shift ;;
    --drafter) DRAFTER=${2:-}; shift; [ $# -gt 0 ] && shift ;;
    --drafter=*) DRAFTER=${1#*=}; shift ;;
    --ui) SABER_CONSOLE=1; shift ;;
    --keep-console) KEEP_CONSOLE=1; shift ;;
    stop) STOP=1; shift ;;
    *) break ;;
  esac
done
case "$TP" in
  2) TP_DEF_CNAME=saber-27b-serve ;;
  1) TP_DEF_CNAME=saber-27b-tp1-serve ;;
  *) echo "--tp $TP: the 27B launcher serves TP=2 (two cards) or TP=1 (one card)" >&2; exit 2 ;;
esac
PORT=${PORT:-8080}
PACKS=${SABER_PACKS:-/mnt/nvme/saber-packs}
PREBUILT=${PREBUILT:-prebuilt/gfx1201}   # CMP27E: a hold's frozen prebuilt dir (a path the container sees: under /work or $SHARED)
SABER=${SABER_BIN:-.cache/target-container/release/saber}   # P27-9d: SABER_BIN = another build, a path under the repo as the container sees /work
OUT=$SHARED/serve-27b
ulimit -c 0
mkdir -p "$OUT"

if [ "$STOP" = 1 ]; then
  # The console goes first: on SIGTERM it stops the engine it started and exits, so it cannot relaunch one.
  if [ "$KEEP_CONSOLE" = 0 ]; then . "$REPO/tools/lib/console.sh"; console_stop || exit 1; fi
  # `stop` stops the CNAME given, else the TP the command names, else whichever 27B server runs.
  if [ -n "${CNAME:-}" ]; then names=("$CNAME")
  elif [ -n "$TP_GIVEN" ]; then names=("$TP_DEF_CNAME")
  else names=(saber-27b-serve saber-27b-tp1-serve); fi
  stopped=0
  for n in "${names[@]}"; do
    $CTR container exists "$n" >/dev/null 2>&1 || $CTR inspect "$n" >/dev/null 2>&1 || continue
    $CTR rm -f "$n" >/dev/null 2>&1 && { echo "stopped $n"; stopped=1; }
  done
  j="${names[*]}"
  [ "$stopped" = 1 ] || echo "${j// / or } was not running"
  exit 0
fi
# The console in front (docs/CONSOLE.md): `SABER_CONSOLE=1 tools/serve_27b.sh [--no-build] [args]` runs `saber ui`
# (tools/serve_console.sh), which starts THIS preset's engine from ~/.config/saber/config.toml (seeded from
# this launcher on a first run) and serves the dashboard on 127.0.0.1:8090. The headless path below is unchanged.
# The console's 27B preset is the default weights (the W4A8-iu8 pack and drafter) at either TP: `--tp 1` seeds a single-card
# config (engine.tp = 1, DEVICE = the card); other packs are picked on its Settings page.
[ "$WEIGHTS" = nari3 ] && WEIGHTS=macaq-w4a8-nari3
if [ "${SABER_CONSOLE:-0}" = 1 ]; then
  [ "$WEIGHTS" = macaq-w4a8-nari3 ] && [ "${DRAFTER:-w4a8}" = w4a8 ] || { echo "SABER_CONSOLE=1: the console's 27B preset is the default weights and drafter; run this launcher without SABER_CONSOLE for --weights $WEIGHTS${DRAFTER:+ --drafter $DRAFTER} (or pick the packs on the console's Settings page)" >&2; exit 2; }
  NB=(); [ "$BUILD" = 0 ] && NB=(--no-build)
  DEVICE=${DEVICE:-0} exec "$REPO/tools/serve_console.sh" --preset qwen27b --tp "$TP" "${NB[@]}" "$@"
fi

# Q / QD: the target / drafter folder names' stems (qwen38-27b-$Q, qwen38-dflash2-drafter$QD; -tp1 at TP=1),
# QF: the fetch_packs.sh target's stem.
case "$WEIGHTS" in
  macaq-w4a8 | macaq-w4a8-nari3)
    DRAFTER=${DRAFTER:-w4a8}
    case "$DRAFTER" in w4a8 | fp8) ;; *) echo "--drafter $DRAFTER: w4a8 (the default) or fp8" >&2; exit 2 ;; esac
    Q=$WEIGHTS; QD=-$DRAFTER; QF=-$WEIGHTS; MODEL=${MODEL:-Qwen3.8-27B-MACaQ-W4A8-SABER}; WIDTHS=${WIDTHS:-1,5,8} ;;
  macaq | macaq-mxfp4) Q=macaq7-bc3; QD=-quarkhead; QF=-macaq; MODEL=${MODEL:-Qwen3.8-27B-MACaQ-MXFP4-SABER}; WIDTHS=${WIDTHS:-1,5,8} ;;
  quark) Q=quark-awq-mxfp4; QD=-quarkhead; QF=-quark; MODEL=${MODEL:-Qwen3.8} ;;
  nvfp4) Q=nvfp4-devfinal; QD=; QF=; MODEL=${MODEL:-Qwen3.8} ;;
  *) echo "--weights $WEIGHTS: macaq-w4a8-nari3 (the default; = nari3), macaq-w4a8, macaq (= macaq-mxfp4), quark or nvfp4" >&2; exit 2 ;;
esac
# --drafter: macaq-w4a8[-nari3] takes w4a8 or fp8 (above); macaq / quark already use the FP8 drafter, so fp8 is the
# only choice there; nvfp4 has its own fp8-head drafter (no choice).
case "$WEIGHTS:${DRAFTER:-}" in
  macaq-w4a8:* | macaq-w4a8-nari3:* | *: | macaq:fp8 | macaq-mxfp4:fp8 | quark:fp8) ;;
  nvfp4:*) echo "--drafter: --weights nvfp4 has no drafter choice" >&2; exit 2 ;;
  *) echo "--drafter $DRAFTER: --weights $WEIGHTS uses the FP8 drafter (fp8); the W4A8-iu8 drafter is paired with --weights macaq-w4a8[-nari3]" >&2; exit 2 ;;
esac
CNAME=${CNAME:-$TP_DEF_CNAME}
if [ "$TP" = 2 ]; then
  MAX_CTX=${MAX_CTX:-262144}
  if [ "$WEIGHTS" != nvfp4 ]; then TIER=${TIER:-qwen38-27b-$Q}; DRAFT=${DRAFT:-qwen38-dflash2-drafter$QD}
  else TIER=${TIER:-qwen38-27b-nvfp4-devfinal-fp8head}; DRAFT=${DRAFT:-qwen38-dflash2-drafter-fp8head}; fi
  TP_ARGS="--engine-tp 2 --engine-device 0 --engine-peer-device 1"
  HIP_DEVICES=${HIP_DEVICES:-0,1}
  BATCHES=${BATCHES:-1,2,3,4,8}
  MAX_SEQS=${MAX_SEQS:-8}
  FETCH=27b$QF
else
  # One card. The container sees only HIP device DEVICE, so inside it the engine's device is 0.
  [ -z "${HIP_DEVICES:-}" ] || { echo "TP=1 takes DEVICE=<one HIP device>, not HIP_DEVICES" >&2; exit 2; }
  DEVICE=${DEVICE:-0}
  [[ "$DEVICE" =~ ^[0-9]+$ ]] || { echo "DEVICE=$DEVICE: TP=1 serves on ONE HIP device index" >&2; exit 2; }
  MAX_CTX=${MAX_CTX:-131072}
  if [ "$WEIGHTS" != nvfp4 ]; then TIER=${TIER:-qwen38-27b-$Q-tp1}; DRAFT=${DRAFT:-qwen38-dflash2-drafter$QD-tp1}
  else TIER=${TIER:-qwen38-27b-nvfp4-devfinal-tp1-fp8head}; DRAFT=${DRAFT:-qwen38-dflash2-drafter-tp1-fp8head}; fi
  TP_ARGS="--engine-tp 1 --engine-device 0"
  HIP_DEVICES=$DEVICE
  MAX_SEQS=${MAX_SEQS:-1}
  [[ "$MAX_SEQS" =~ ^[0-9]+$ ]] && [ "$MAX_SEQS" -ge 1 ] || { echo "MAX_SEQS=$MAX_SEQS: a sequence count >= 1" >&2; exit 2; }
  # the engine refuses a decode batch larger than its sequences: the rungs of 1,2,4,8 up to MAX_SEQS
  if [ -z "${BATCHES:-}" ]; then
    BATCHES=1; for b in 2 4 8; do [ "$b" -le "$MAX_SEQS" ] && BATCHES+=",$b"; done
  fi
  FETCH=27b$QF-tp1
fi
case "$WEIGHTS:${DRAFTER:-}" in macaq-w4a8*:fp8) FETCH="$FETCH (with DRAFTER=fp8)" ;; esac
if [ "$WEIGHTS" != nvfp4 ]; then TOKENIZER=${TOKENIZER:-/work/.cache/quark27b.tokenizer.json}
else TOKENIZER=${TOKENIZER:-/work/.cache/template_corpus.tokenizer.json}; fi
CHAT_TEMPLATE=${CHAT_TEMPLATE:-/work/.cache/template_corpus.jinja}
# FN66: `--warm-prompts FILE` -- the file is copied where the container sees it ($OUT) and the
# launcher reports ready only after the server's `warmprompts done` line.
ARGS=()
WARM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --warm-prompts) WARM=${2:-}; shift; [ $# -gt 0 ] && shift ;;
    --warm-prompts=*) WARM=${1#*=}; shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
if [ -n "$WARM" ]; then
  [ -f "$WARM" ] || { echo "--warm-prompts: no file '$WARM'" >&2; exit 1; }
  cp -- "$WARM" "$OUT/warm-prompts.txt" || exit 1
  ARGS+=(--warm-prompts "$OUT/warm-prompts.txt")
fi

is_fitq_src() {
  local p="$1"
  [ -f "$p" ] && [[ "$p" == *.fitq ]] && return 0
  [ -d "$p" ] && [ ! -f "$p/manifest.json" ] && compgen -G "$p/*.fitq" >/dev/null && return 0
  return 1
}

PACK_ARG="/packs/$TIER"
DRAFT_ARGS="--engine-draft-block ${DRAFT_BLOCK:-8} --engine-draft-pack /packs/$DRAFT"
FITQ_MOUNTS=()
if [ -n "${PACK:-}" ]; then
  PACK_ARG="$PACK"
  _pdir=$([ -f "$PACK" ] && dirname "$PACK" || echo "$PACK")
  FITQ_MOUNTS+=(-v "$_pdir":"$_pdir":ro)
  if [ -f "$_pdir/tokenizer.json" ] && [ "$TOKENIZER" = /mnt/nvme/models/Qwen3.8-27B-Quark-AWQ-MXFP4/tokenizer.json ]; then
    TOKENIZER="$_pdir/tokenizer.json"
  fi
  if [ "$MODEL" = Qwen3.8-27B-MACaQ-MXFP4 ] && is_fitq_src "$PACK"; then
    MODEL=$(basename "$_pdir")
  fi
  if [ "${DRAFT_PACK:-none}" = none ] || [ "${DRAFT_PACK:-none}" = off ]; then
    DRAFT_ARGS="--engine-draft-block 0"
  else
    _ddir=$([ -f "$DRAFT_PACK" ] && dirname "$DRAFT_PACK" || echo "$DRAFT_PACK")
    FITQ_MOUNTS+=(-v "$_ddir":"$_ddir":ro)
    DRAFT_ARGS="--engine-draft-block ${DRAFT_BLOCK:-8} --engine-draft-pack $DRAFT_PACK"
  fi
fi

SERVE_CMD="$SABER serve --engine real $TP_ARGS \
  --hip-lib /opt/rocm/lib/libamdhip64.so.7 --pack $PACK_ARG --prebuilt ${PREBUILT:-prebuilt/gfx1201} \
  --tokenizer $TOKENIZER --chat-template $CHAT_TEMPLATE \
  --engine-max-ctx $MAX_CTX --engine-prefill-rows 96,128,192,256,320,384,512,768,1024,1536,2048 \
  --engine-decode-batches $BATCHES --engine-decode-widths ${WIDTHS:-1,8} --engine-max-seqs $MAX_SEQS $DRAFT_ARGS \
  --engine-budget-mib ${BUDGET_MIB:-30500} --engine-rectangular-widths --served-model-name $MODEL --host 0.0.0.0 --port $PORT ${ARGS[*]}"
# SABER_PRINT_CMD=1: print the engine's argv (one word a line) and exit before any guard, build or
# boot -- the console's composition test (saber-console `launcher_parity`) compares against it.
if [ "${SABER_PRINT_CMD:-0}" = 1 ]; then printf '%s\n' $SERVE_CMD; exit 0; fi

if [ "$TP" = 2 ]; then
  if $CTR ps --format '{{.Names}}' | grep -qE '^saber-fn|^saber-flashnext-serve|^saber-27b-tp1-serve'; then
    echo "another saber server or an agent hold holds the cards; stop it or wait:" >&2
    $CTR ps --format '  {{.Names}} {{.Status}}' | grep saber >&2; exit 1
  fi
else
  # TP=1: refuse if any running saber container holds this card (one with no HIP_VISIBLE_DEVICES
  # is taken to hold every card), our own name included -- stop it first, or pick another DEVICE.
  for n in $($CTR ps --format '{{.Names}}' | grep '^saber'); do
    hv=$($CTR inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$n" 2>/dev/null | sed -n 's/^HIP_VISIBLE_DEVICES=//p' | head -1)
    case ",${hv:-all}," in
      *",$DEVICE,"* | ",all,")
        echo "container $n holds HIP device $DEVICE (HIP_VISIBLE_DEVICES=${hv:-unset}); stop it, wait, or pick another DEVICE" >&2
        exit 1 ;;
    esac
  done
fi
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE ":$PORT\$"; then echo "port $PORT is already in use" >&2; exit 1; fi
for f in "$TOKENIZER" "$CHAT_TEMPLATE"; do
  case "$f" in /work/*) f=$REPO/${f#/work/} ;; esac
  [ -f "$f" ] || { echo "missing $f (the 27B serve plane's tokenizer / chat template; run tools/fetch_packs.sh $FETCH)" >&2; exit 1; }
done
if [ -n "${PACK:-}" ]; then
  [ -d "$PACK" ] || is_fitq_src "$PACK" || { echo "missing pack or .fitq $PACK" >&2; exit 1; }
else
  [ -d "$PACKS/$TIER" ] && [ -d "$PACKS/$DRAFT" ] || { echo "missing pack $PACKS/$TIER or $PACKS/$DRAFT (run tools/fetch_packs.sh $FETCH)" >&2; exit 1; }
  if [ "$TP" = 1 ]; then
    for f in "$PACKS/$TIER/rank0.pack" "$PACKS/$DRAFT/rank0.pack"; do
      [ -f "$f" ] || { echo "missing $f (TP=1 needs the single-card packs: run tools/fetch_packs.sh $FETCH)" >&2; exit 1; }
    done
    [ ! -e "$PACKS/$TIER/rank1.pack" ] || { echo "$PACKS/$TIER is a TP=2 pack (it has rank1.pack); TP=1 needs the -tp1 packs from tools/fetch_packs.sh $FETCH" >&2; exit 1; }
  fi
fi

if [ "$BUILD" = 1 ]; then
  mkdir -p "$REPO/.cache/target-container" "$REPO/.cache/cargo-registry"
  echo "== $(date '+%F %T') building the release binary in the dev image ($(git -C "$REPO" rev-parse --short HEAD))"
  $CTR run --rm "${CTR_USER[@]}" --security-opt label=disable -v "$REPO":/work \
    -v "$REPO/.cache/cargo-registry":/opt/rust/cargo/registry -e CARGO_TARGET_DIR=/work/.cache/target-container \
    -w /work --entrypoint bash "$IMG" -c "cargo build --release -p saber-cli 2>&1 | tail -3" | tee "$OUT/build.log"
fi
[ -x "$REPO/$SABER" ] || { echo "no release binary at $SABER" >&2; exit 1; }

CACHE_REAL=$(readlink -f "$REPO/.cache")
# FN73: a server that exits is reported with ITS exit code (86 = a rank failed: the log's last
# line is `saber: FATAL rank R: <reason>`), and this script exits with it -- never a masked 1.
died() {
  local rc
  rc=$($CTR inspect -f '{{.State.ExitCode}}' "$CNAME" 2>/dev/null)
  [[ "$rc" =~ ^[0-9]+$ ]] || rc=1
  echo "the server exited $1 with code $rc$([ "$rc" = 86 ] && echo ' (a rank failed: FN73)'):" >&2
  $CTR logs "$CNAME" 2>&1 | tail -30 >&2
  [ "$rc" -ne 0 ] && exit "$rc"
  exit 1
}
$CTR rm -f "$CNAME" >/dev/null 2>&1 || true
$CTR run -d --name "$CNAME" --security-opt label=disable --security-opt seccomp=unconfined \
  "${CTR_GPU[@]}" "${CTR_USER[@]}" --ipc=host --network=host \
  -v "$REPO":/work -v "$PACKS":/packs:ro ${FITQ_MOUNTS[@]+"${FITQ_MOUNTS[@]}"} -v "$CACHE_REAL":"$CACHE_REAL" -v "$SHARED":"$SHARED" \
  -v "$REPO/.cache/cargo-registry":/opt/rust/cargo/registry -w /work \
  -e SABER_P2P_MODE="${SABER_P2P_MODE:-sdma}" \
  -e HIP_VISIBLE_DEVICES="$HIP_DEVICES" -e GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-3}" -e CUDA_VISIBLE_DEVICES= -e LD_LIBRARY_PATH=/opt/rocm/lib \
  -e SABER_ONE_PROC="${SABER_ONE_PROC:-1}" \
  -e CARGO_TARGET_DIR=/work/.cache/target-container --entrypoint /bin/bash "$IMG" \
  -c "ulimit -c 0; exec ${SERVE_PREFIX:-} $SERVE_CMD" >/dev/null || { echo "$CTR run failed" >&2; exit 1; }
echo "== $(date '+%T') booting $CNAME on :$PORT ($([ "$TP" = 1 ] && echo "TP=1 on HIP device $DEVICE, ")max ctx $MAX_CTX per sequence; the pack loads from NVMe)"
for i in $(seq 1 900); do
  curl -s --max-time 2 "localhost:$PORT/v1/models" >/dev/null 2>&1 && break
  if [ "$($CTR inspect -f '{{.State.Running}}' "$CNAME" 2>/dev/null)" != true ]; then
    died "before it listened"
  fi
  sleep 1
done
curl -s --max-time 2 "localhost:$PORT/v1/models" >/dev/null 2>&1 || { echo "never listened in 900 s" >&2; exit 1; }
if [ -n "$WARM" ]; then
  echo "== $(date '+%T') warming the prompt cache from $WARM (a request sent now queues behind it)"
  for j in $(seq 1 1800); do
    $CTR logs "$CNAME" 2>&1 | grep -q '^warmprompts done' && break
    if [ "$($CTR inspect -f '{{.State.Running}}' "$CNAME" 2>/dev/null)" != true ]; then
      died "while warming"
    fi
    sleep 2
  done
  $CTR logs "$CNAME" 2>&1 | grep -E '^(fnserve: --warm-prompts|prefixcache|warmprompt)'
fi
echo "== $(date '+%T') serving after ${i} s: http://$(hostname -I 2>/dev/null | awk '{print $1}'):$PORT/v1  (model: $MODEL)"
curl -s "localhost:$PORT/v1/models" | head -c 300; echo
echo "== a later exit: \`$CTR wait $CNAME\` prints the server's exit code (86 = a rank failed; the log's last line names it)"
