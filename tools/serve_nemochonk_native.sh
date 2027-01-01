#!/usr/bin/env bash
# Native FITQ EP=2/TP=2 server launcher for NemoChonk-Nano-95B-A7B-Preview (Mistral 5).
# Single-process dual-GPU execution on 2x R9700 (HIP_VISIBLE_DEVICES=0,1).
set -euo pipefail

REPO=${SABER_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
BUILD=1
while [ $# -gt 0 ]; do
  case "$1" in
    --no-build) BUILD=0; shift ;;
    -h|--help)
      echo "Usage: tools/serve_nemochonk_native.sh [--no-build] [nemochonk-serve options]"
      exit 0 ;;
    *) break ;;
  esac
done

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8090}
MODEL_DIR=${NEMOCHONK_MODEL:-${SABER_PACK:-/srv/models/saber-models/models/nemochonk-nano-95b-fitq}}
DFLASH2_DIR=${NEMOCHONK_DFLASH2:-${SABER_DFLASH2:-${SABER_DRAFT_PACK:-}}}
HIP_DEVICES=${HIP_DEVICES:-0,1}
MAX_CTX=${MAX_CTX:-131072}
MAX_CHUNK=${MAX_CHUNK:-64}
SERVED_NAME=${MODEL:-NemoChonk-Nano-95B-A7B-Preview}
ROCM=${ROCM_PATH:-/opt/rocm}
HIP_LIB=${HIP_LIB:-$ROCM/lib/libamdhip64.so.7}
PREBUILT=${PREBUILT:-$REPO/prebuilt/gfx1201}
BIN=${NEMOCHONK_BIN:-$REPO/target/release/nemochonk-serve}

[[ "$HIP_DEVICES" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || {
  echo "HIP_DEVICES must list numeric device indices" >&2; exit 2
}
IFS=',' read -r -a _devs <<< "$HIP_DEVICES"
declare -A seen=()
for device in "$@"; do
  case "$device" in
    --host|--host=*|--port|--port=*|--devices|--devices=*)
      echo "Use HOST, PORT and HIP_DEVICES for network and device settings" >&2; exit 2 ;;
  esac
done
for device in "${_devs[@]}"; do
  [[ -z "${seen[$device]:-}" ]] || { echo "duplicate HIP device $device" >&2; exit 2; }
  seen[$device]=1
done
python3 - "$HOST" "$PORT" <<'PYPORT'
import socket, sys
host, port = sys.argv[1:]
if not port.isdecimal() or not 1 <= int(port) <= 65535:
    sys.exit("invalid PORT")
family, kind, proto, _, addr = socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM)[0]
with socket.socket(family, kind, proto) as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(addr)
PYPORT

if [ ! -f "$MODEL_DIR/model.fitq" ] && [ ! -f "$MODEL_DIR/fitq_manifest.json" ]; then
  echo "missing $MODEL_DIR/model.fitq or $MODEL_DIR/fitq_manifest.json" >&2; exit 1
fi
for f in "$MODEL_DIR/tekken.json" "$HIP_LIB"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
[ -d "$PREBUILT" ] || { echo "missing prebuilt dir $PREBUILT" >&2; exit 1; }
EXTRA_DFLASH=()
if [ -n "$DFLASH2_DIR" ]; then
  [ -d "$DFLASH2_DIR" ] || { echo "missing DFLASH2_DIR $DFLASH2_DIR" >&2; exit 1; }
  EXTRA_DFLASH=(--dflash2 "$DFLASH2_DIR")
fi

if [ "$BUILD" = 1 ]; then
  (cd "$REPO" && cargo build --release -p saber-cli --bin nemochonk-serve)
fi
[ -x "$BIN" ] || { echo "no executable nemochonk-serve binary at $BIN" >&2; exit 1; }

# Map HIP_VISIBLE_DEVICES count to local device indices 0,1,...
LOCAL_DEVS=$(seq -s, 0 $((${#_devs[@]} - 1)))

ulimit -c 0
ulimit -Sn 65536 2>/dev/null || true
export LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-3}" CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false
echo "== starting native NemoChonk FITQ on $HOST:$PORT (EP=${#_devs[@]}, HIP_VISIBLE_DEVICES=$HIP_DEVICES, max ctx $MAX_CTX)" >&2
exec env \
  HIP_VISIBLE_DEVICES="$HIP_DEVICES" \
  "$BIN" \
  --model "$MODEL_DIR" \
  --prebuilt "$PREBUILT" \
  --hip-lib "$HIP_LIB" \
  --devices "$LOCAL_DEVS" \
  --max-ctx "$MAX_CTX" \
  --max-chunk "$MAX_CHUNK" \
  --host "$HOST" \
  --port "$PORT" \
  --served-name "$SERVED_NAME" \
  "${EXTRA_DFLASH[@]}" \
  "$@"
