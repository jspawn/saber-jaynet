#!/usr/bin/env bash
# Serve Qwen3.8 Flash-Next at TP=2 directly on the host with shipped gfx1201 code objects.
# The server runs in the foreground; stop it with Ctrl-C. Extra arguments go to `saber engine`.
set -euo pipefail

REPO=${SABER_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
NVME=${SABER_NVME:-/mnt/nvme}
SHARED=${SABER_SHARED:-$REPO/.cache}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
BUILD=1
RECORD=${SABER_RECORD_ROUTES:-0}

usage() {
  cat <<'EOF'
Usage: tools/serve_flashnext_native.sh [--no-build] [--record-routes] [saber engine options]

  --no-build       Reuse target/release/saber instead of building it first.
  --record-routes  Record served expert routes under SABER_NVME/saber-kv/routes.

Common overrides: SABER_NVME, SABER_SHARED, PACK, FN_TRUNK, FN_KV, FN_EXPERTS,
FN_LOOP_ADAPTER, FN_LOOP_PASSES, FN_LOOP_CD_OMEGA,
FN_AGENT_DEFAULTS, FN_PREFIX_TREE_CUTS, CHAT_TEMPLATE, FN_OUT, HIP_DEVICES,
ROCM_PATH, SABER_BIN, PREBUILT, HOST, PORT, MODEL. HOST defaults to loopback.
The server uses both GPUs and runs in the foreground (stop with Ctrl-C).
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --no-build) BUILD=0; shift ;;
    --record-routes) RECORD=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac
done
ARGS=("$@")

if [ -d "$NVME/saber-packs/qwen38-flashnext-macaq-tp2-trunk8" ]; then
  PACK_DEFAULT=$NVME/saber-packs/qwen38-flashnext-macaq-tp2-trunk8
elif [ -d "$NVME/saber-packs/qwen38-flashnext-quark-ep2-trunk8" ]; then
  PACK_DEFAULT=$NVME/saber-packs/qwen38-flashnext-quark-ep2-trunk8
else
  PACK_DEFAULT=$NVME/saber-packs/qwen38-flashnext-quark-trunk8
fi
PACK=${PACK:-$PACK_DEFAULT}
IS_FITQ=0
if [[ -f "$PACK" && ( "${PACK,,}" == *.fitq || "${PACK##*/}" == fitq_manifest.json ) ]]; then
  IS_FITQ=1
elif [[ -d "$PACK" && ! -f "$PACK/manifest.json" ]]; then
  if [[ -f "$PACK/fitq_manifest.json" ]] || compgen -G "$PACK/*.fitq" >/dev/null; then
    IS_FITQ=1
  fi
fi
FN_TRUNK=${FN_TRUNK:-w8-hc8-head}
if [ -n "${FN_KV:-}" ]; then
  FN_KV=$FN_KV
elif [ "$IS_FITQ" = 1 ]; then
  FN_KV=bf16
else
  FN_KV=fp8
fi
FN_ELASTIC_KV_MAX=${FN_ELASTIC_KV_MAX:-0.5}
FN_EXPERTS=${FN_EXPERTS:-tp2}
HIP_DEVICES=${HIP_DEVICES:-0,1}
ROCM=${ROCM_PATH:-/opt/rocm}
HIP_LIB=${HIP_LIB:-$ROCM/lib/libamdhip64.so.7}
HSA_LIB=${HSA_LIB:-$ROCM/lib/libhsa-runtime64.so.1}
PREBUILT=${PREBUILT:-$REPO/prebuilt/gfx1201}
SABER=${SABER_BIN:-$REPO/target/release/saber}
FN_OUT=${FN_OUT:-$SHARED/serve-flashnext/run}
KV_DIR=${FN_KV_DIR:-$NVME/saber-kv}
MODEL=${MODEL:-Qwen3.8-Flash-Next}
FN_PREFIX_TREE_CUTS=${FN_PREFIX_TREE_CUTS:-asst}
CHAT_TEMPLATE=${CHAT_TEMPLATE:-$REPO/tools/templates/daisyrose_trailing_system.jinja}

has_flag() {
  local wanted=$1 arg
  shift
  for arg in "$@"; do
    case "$arg" in
      "$wanted"|"$wanted="*) return 0 ;;
    esac
  done
  return 1
}

if [ "${FN_AGENT_DEFAULTS:-1}" = 1 ]; then
  # 26.12.4.1: --fn-prefix-tree-ram-gib defaults to `auto` in the engine (auto-sized from
  # live MemAvailable up to 4.5 GiB/rank, min-agreed across TP=2 ranks).
  DEFAULTS=(
    --fn-kv-lazy 1024
    --fn-prefix-tree-cuts "$FN_PREFIX_TREE_CUTS"
    --fn-prefill-yield 1
    --fn-ring-idle ''
    --fn-kv-admit-slab-tokens 338592
    --spec-couple on
  )
  for ((i = 0; i < ${#DEFAULTS[@]}; i += 2)); do
    flag=${DEFAULTS[i]}
    value=${DEFAULTS[i + 1]}
    has_flag "$flag" "${ARGS[@]}" && continue
    if { [ "$flag" = --fn-kv-lazy ] || [ "$flag" = --fn-kv-admit-slab-tokens ]; } && has_flag --fn-kv-ram-gib "${ARGS[@]}"; then
      continue
    fi
    ARGS+=("$flag")
    [ -z "$value" ] || ARGS+=("$value")
  done
fi

if [ -n "$CHAT_TEMPLATE" ] && [ -f "$CHAT_TEMPLATE" ] && ! has_flag --fn-chat-template "${ARGS[@]}"; then
  ARGS+=(--fn-chat-template "$CHAT_TEMPLATE")
fi

if [ -n "${FN_LOOP_ADAPTER:-}" ] && ! has_flag --fn-loop-adapter "${ARGS[@]}" && ! has_flag --loop-adapter "${ARGS[@]}"; then
  ARGS+=(--fn-loop-adapter "$FN_LOOP_ADAPTER")
fi
if [ -n "${FN_LOOP_PASSES:-}" ] && ! has_flag --fn-loop-passes "${ARGS[@]}" && ! has_flag --loop-passes "${ARGS[@]}"; then
  ARGS+=(--fn-loop-passes "$FN_LOOP_PASSES")
fi
if [ -n "${FN_LOOP_CD_OMEGA:-}" ] && ! has_flag --fn-loop-cd-omega "${ARGS[@]}" && ! has_flag --loop-cd-omega "${ARGS[@]}"; then
  ARGS+=(--fn-loop-cd-omega "$FN_LOOP_CD_OMEGA")
fi

REC_ARGS=()
if [ "$RECORD" = 1 ]; then
  ROUTES=$NVME/saber-kv/routes/$(date +%F)
  mkdir -p "$ROUTES"
  REC_ARGS=(--fn-route-record "$ROUTES")
  echo "== recording the served routes to $ROUTES" >&2
fi

PROMPT_ARGS=()
PROMPTS=$SHARED/ws-fn3/ref/run1
[ ! -d "$PROMPTS" ] || PROMPT_ARGS=(--prompt-ids "$PROMPTS")

[[ "$HIP_DEVICES" =~ ^[0-9]+,[0-9]+$ ]] || { echo "HIP_DEVICES=$HIP_DEVICES: Flash-Next TP=2 needs exactly two HIP device indices" >&2; exit 2; }
if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet qwen_prod_nvfp4; then
  echo "prod's unit qwen_prod_nvfp4 is ACTIVE; refusing to boot a second server on the cards" >&2
  exit 1
fi
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE ":$PORT\$"; then
  echo "port $PORT is already in use" >&2
  exit 1
fi
for f in "$HIP_LIB" "$HSA_LIB"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
if [ "$IS_FITQ" = 0 ]; then
  for f in "$PACK/manifest.json" "$PACK/rank0/trunk8.pack" "$PACK/rank1/trunk8.pack"; do
    [ -f "$f" ] || { echo "missing $f (run tools/fetch_packs.sh flashnext)" >&2; exit 1; }
  done
fi
[ -d "$PREBUILT" ] || { echo "missing prebuilt kernel directory $PREBUILT" >&2; exit 1; }

if [ "$BUILD" = 1 ]; then
  (cd "$REPO" && cargo build --release -p saber-cli)
fi
[ -x "$SABER" ] || { echo "no executable release binary at $SABER" >&2; exit 1; }
mkdir -p "$FN_OUT" "$KV_DIR"

CMD=(
  "$SABER" engine
  --pack "$PACK"
  --fn-trunk "$FN_TRUNK"
  --fn-kv-dtype "$FN_KV"
  --fn-kv-dir "$KV_DIR"
  --fn-vram-elastic-kv-max-gib "$FN_ELASTIC_KV_MAX"
  --fn-experts "$FN_EXPERTS"
  "${PROMPT_ARGS[@]}"
  --tp 2
  --hip-lib "$HIP_LIB"
  --prebuilt "$PREBUILT"
  --fn-out "$FN_OUT"
  --fn-serve "$PORT"
  --fn-host "$HOST"
  --fn-served-name "$MODEL"
  --fn-thinking on
  "${REC_ARGS[@]}"
  "${ARGS[@]}"
)

ulimit -c 0
ulimit -Sn 65536 2>/dev/null || true
echo "== starting native Flash-Next on $HOST:$PORT (TP=2, HIP_VISIBLE_DEVICES=$HIP_DEVICES; pack loads from NVMe)" >&2
exec env \
  HIP_VISIBLE_DEVICES="$HIP_DEVICES" \
  GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-3}" \
  SABER_P2P_MODE="${SABER_P2P_MODE:-sdma}" \
  SABER_ONE_PROC="${SABER_ONE_PROC:-1}" \
  SABER_NVME="$NVME" \
  CUDA_VISIBLE_DEVICES= \
  TOKENIZERS_PARALLELISM=false \
  PYTHONDONTWRITEBYTECODE=1 \
  LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "${CMD[@]}"
