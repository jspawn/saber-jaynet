#!/usr/bin/env bash
# Serve Occamy (self-contained MXFP4 W4A8 pack or FP8 experts + BF16 dense/shared/KV)
# on two consecutive GPUs.
# JayNet's saber-serve.sh supplies the environment and handles graceful TP2 stop.
set -euo pipefail

REPO=${SABER_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
BUILD=1
while [ $# -gt 0 ]; do
  case "$1" in
    --no-build) BUILD=0; shift ;;
    -h|--help)
      echo "Usage: tools/serve_occamy_native.sh [--no-build] [occamy-exec options]"
      exit 0 ;;
    *) break ;;
  esac
done

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8090}
W4A8_PACK=${OCCAMY_W4A8_PACK:-}
if [ -n "$W4A8_PACK" ]; then
  CHECKPOINT=${OCCAMY_CHECKPOINT:-$W4A8_PACK}
else
  FP8=${OCCAMY_FP8:?set OCCAMY_W4A8_PACK or OCCAMY_FP8 to the Occamy pack}
  LAYERS=${OCCAMY_LAYERS:?set OCCAMY_LAYERS to the BF16 all-layer pack}
  GLOBALS=${OCCAMY_GLOBALS:?set OCCAMY_GLOBALS to the BF16 globals pack}
  CHECKPOINT=${OCCAMY_CHECKPOINT:?set OCCAMY_CHECKPOINT to the BF16 checkpoint}
fi
MTP=${OCCAMY_MTP:-}
HIP_DEVICES=${HIP_DEVICES:-0,1}
DEVICE=${DEVICE:-${HIP_DEVICES%,*}}
MAX_CTX=${MAX_CTX:-262144}
MAX_ROWS=${MAX_ROWS:-64}
MAX_REQUESTS=${MAX_REQUESTS:-1}
SPEC_DEPTH=${SPEC_DEPTH:-1}
MODEL=${MODEL:-occamy-1.0}
CHAT_TEMPLATE=${CHAT_TEMPLATE:-}
ROCM=${ROCM_PATH:-/opt/rocm}
HIP_LIB=${HIP_LIB:-$ROCM/lib/libamdhip64.so.7}
PREBUILT=${PREBUILT:-$REPO/prebuilt/gfx1201}
SABER=${SABER_BIN:-$REPO/target/release/saber}

[[ "$HIP_DEVICES" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ && "${HIP_DEVICES%,*}" != "${HIP_DEVICES#*,}" ]] \
  || { echo "Occamy TP=2 needs exactly two distinct HIP device indices" >&2; exit 2; }
[[ "$DEVICE" =~ ^[0-9]+$ ]] || { echo "Occamy rank-0 DEVICE must be numeric" >&2; exit 2; }
[ "$DEVICE" = "${HIP_DEVICES%,*}" ] \
  || { echo "DEVICE must be the first HIP_DEVICES card" >&2; exit 2; }
if [ -n "$W4A8_PACK" ]; then
  for d in "$W4A8_PACK" "$CHECKPOINT" "$PREBUILT"; do
    [ -d "$d" ] || { echo "missing directory $d" >&2; exit 1; }
  done
  for f in "$W4A8_PACK/manifest.json" "$W4A8_PACK/rank0/dense.pack" \
           "$W4A8_PACK/rank1/dense.pack" "$W4A8_PACK/shared/dense.pack"; do
    [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
  done
else
  for d in "$FP8" "$LAYERS" "$GLOBALS" "$CHECKPOINT" "$PREBUILT"; do
    [ -d "$d" ] || { echo "missing directory $d" >&2; exit 1; }
  done
fi
for f in "$CHECKPOINT/config.json" "$CHECKPOINT/tokenizer.json" "$HIP_LIB"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
if [ -n "$CHAT_TEMPLATE" ]; then
  [ -f "$CHAT_TEMPLATE" ] || { echo "missing chat template $CHAT_TEMPLATE" >&2; exit 1; }
else
  [ -f "$CHECKPOINT/chat_template.jinja" ] || { echo "missing $CHECKPOINT/chat_template.jinja" >&2; exit 1; }
fi
if [ -n "$MTP" ]; then
  if [ -d "$MTP" ]; then
    for f in "$MTP/manifest.json" "$MTP/rank0/dense.pack" \
             "$MTP/rank1/dense.pack" "$MTP/shared/dense.pack"; do
      [ -f "$f" ] || { echo "missing MTP pack file $f" >&2; exit 1; }
    done
  elif [ ! -f "$MTP" ]; then
    echo "missing MTP head $MTP" >&2
    exit 1
  fi
  [ "$MAX_REQUESTS" = 1 ] || { echo "Occamy MTP needs MAX_REQUESTS=1" >&2; exit 1; }
fi
if [ "$BUILD" = 1 ]; then
  (cd "$REPO" && cargo build --release -p saber-cli)
fi
[ -x "$SABER" ] || { echo "no executable Occamy-capable binary at $SABER" >&2; exit 1; }

CMD=(
  "$SABER" occamy-exec
)
if [ -n "$W4A8_PACK" ]; then
  CMD+=(--w4a8-pack "$W4A8_PACK")
  MODE="W4A8"
else
  CMD+=(--layers "$LAYERS" --globals "$GLOBALS" --fp8-experts "$FP8")
  MODE="FP8"
fi
CMD+=(
  --checkpoint "$CHECKPOINT"
  --prebuilt "$PREBUILT"
  --device 0  # HIP_VISIBLE_DEVICES maps the selected pair to logical 0,1
  --max-ctx "$MAX_CTX"
  --max-rows "$MAX_ROWS"
  --max-requests "$MAX_REQUESTS"
  --spec-depth "$SPEC_DEPTH"
  --host "$HOST"
  --serve "$PORT"
  --served-name "$MODEL"
  --hip-lib "$HIP_LIB"
)
if [ -n "$MTP" ]; then
  CMD+=(--mtp "$MTP")
fi
if [ -n "$CHAT_TEMPLATE" ]; then
  CMD+=(--chat-template "$CHAT_TEMPLATE")
fi
CMD+=("$@")

ulimit -c 0
echo "== starting Occamy $MODE on $HOST:$PORT (TP=2, HIP_VISIBLE_DEVICES=$HIP_DEVICES, max ctx $MAX_CTX)" >&2
exec env \
  HIP_VISIBLE_DEVICES="$HIP_DEVICES" \
  GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-3}" \
  CUDA_VISIBLE_DEVICES= \
  LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "${CMD[@]}"
