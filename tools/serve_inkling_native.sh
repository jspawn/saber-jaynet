#!/usr/bin/env bash
# Serve Inkling 2 Mini at TP=2 directly on the host with shipped gfx1201 code objects.
set -euo pipefail

REPO=${SABER_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
NVME=${SABER_NVME:-/mnt/nvme}
SHARED=${SABER_SHARED:-$REPO/.cache}
PACK=${INK_PACK:-$NVME/saber-packs/inkling-2-mini-nvfp4}
PREBUILT=${PREBUILT:-$REPO/prebuilt/gfx1201}
SABER=${SABER_BIN:-$REPO/target/release/saber}
HIP_DEVICES=${HIP_DEVICES:-0,1}
ROCM=${ROCM_PATH:-/opt/rocm}
HIP_LIB=${HIP_LIB:-$ROCM/lib/libamdhip64.so.7}
HSA_LIB=${HSA_LIB:-$ROCM/lib/libhsa-runtime64.so.1}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
MODEL=${MODEL:-Inkling-2-Mini}
MAX_CTX=${MAX_CTX:-262144}
MAX_SEQS=${MAX_SEQS:-1}
INK_OUT=${INK_OUT:-$SHARED/serve-inkling/run}
BUILD=1

usage() {
  cat <<'EOF'
Usage: tools/serve_inkling_native.sh [--no-build] [saber engine options]

  --no-build  Reuse target/release/saber instead of building it first.

The TP2 server listens on $HOST:$PORT (default 127.0.0.1:8080), uses both
GPUs, and runs in the foreground. Stop it with Ctrl-C or SIGTERM.
The validated JayNet configuration is one sequence with 262144 context tokens.
A real 140047-token prompt passed; the prefix cache remains off by default.
Inkling reasoning and tool-call parsers are enabled by default.

Environment overrides: SABER_NVME, SABER_SHARED, INK_PACK, SABER_BIN,
PREBUILT, HIP_DEVICES, ROCM_PATH, HIP_LIB, HSA_LIB, HOST, PORT, MODEL,
MAX_CTX, MAX_SEQS, INK_OUT.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --no-build) BUILD=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac
done

[[ "$HIP_DEVICES" =~ ^[0-9]+,[0-9]+$ ]] || { echo "HIP_DEVICES=$HIP_DEVICES: Inkling TP=2 needs exactly two HIP device indices" >&2; exit 2; }
if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet qwen_prod_nvfp4; then
  echo "prod's unit qwen_prod_nvfp4 is ACTIVE; refusing to boot a second server on the cards" >&2
  exit 1
fi
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE ":$PORT\$"; then
  echo "port $PORT is already in use" >&2
  exit 1
fi
for path in \
  "$PACK/manifest.json" \
  "$PACK/base/model.safetensors.index.json" \
  "$PACK/base/config.json" \
  "$PACK/base/generation_config.json" \
  "$PACK/base/tokenizer.json" \
  "$PACK/base/chat_template.jinja" \
  "$PACK/rank0/dense.json" \
  "$PACK/rank1/dense.json" \
  "$PACK/shared/dense.json" \
  "$PACK/draft/manifest.json" \
  "$PACK/trunk8/manifest.json" \
  "$HIP_LIB" \
  "$HSA_LIB"; do
  [ -f "$path" ] || { echo "missing $path (run tools/fetch_packs.sh inkling)" >&2; exit 1; }
done
[ -d "$PREBUILT" ] || { echo "missing prebuilt kernel directory $PREBUILT" >&2; exit 1; }

if [ "$BUILD" = 1 ]; then
  (cd "$REPO" && cargo build --release -p saber-cli)
fi
[ -x "$SABER" ] || { echo "no executable release binary at $SABER" >&2; exit 1; }
mkdir -p "$INK_OUT"

CMD=(
  "$SABER" engine
  --pack "$PACK"
  --tp 2
  --prebuilt "$PREBUILT"
  --hip-lib "$HIP_LIB"
  --ink-serve "$PORT"
  --ink-host "$HOST"
  --ink-served-name "$MODEL"
  --ink-serve-ctx "$MAX_CTX"
  --ink-serve-seqs "$MAX_SEQS"
  --ink-out "$INK_OUT"
  "$@"
)

ulimit -c 0
echo "== starting native Inkling 2 Mini on $HOST:$PORT (TP=2, HIP_VISIBLE_DEVICES=$HIP_DEVICES, ctx=$MAX_CTX, seqs=$MAX_SEQS)" >&2
exec env \
  HIP_VISIBLE_DEVICES="$HIP_DEVICES" \
  GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-3}" \
  CUDA_VISIBLE_DEVICES= \
  TOKENIZERS_PARALLELISM=false \
  PYTHONDONTWRITEBYTECODE=1 \
  LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "${CMD[@]}"
