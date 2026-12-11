#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SABER="${SABER_BIN:-$ROOT/target/release/saber}"
PREBUILT="${PREBUILT:-$ROOT/prebuilt/gfx1201}"
PACK="${QWEN4_PACK:-/srv/models/saber-models/saber-packs/qwen4-35b-a3b-mxfp4-w4a8}"
DFLASH2_PACK="${QWEN4_DFLASH2_PACK-/srv/models/saber-models/saber-packs/qwen4-35b-a3b-dflash2}"
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8090}
HIP_DEVICES=${HIP_DEVICES:-0,1}
MAX_CTX=${MAX_CTX:-262144}
MAX_ROWS=${MAX_ROWS:-2048}
MAX_REQUESTS=${MAX_REQUESTS:-2}
PREFIX_CACHE_MIB=${PREFIX_CACHE_MIB:-8192}
PLE_CACHE_MIB=${PLE_CACHE_MIB:-4096}
PLE_QD=${PLE_QD:-32}
SERVED_NAME=${SERVED_NAME:-qwen4-35b-a3b}
USE_DFLASH2=${USE_DFLASH2:-1}
LM_HEAD_W8=${LM_HEAD_W8:-1}
DFLASH2_W8=${DFLASH2_W8:-1}
DFLASH2_VOCAB=${DFLASH2_VOCAB:-98304}
MOE_TOPK=${MOE_TOPK:-8}
MOE_EQ4=${MOE_EQ4:-0}
USE_VISION=${USE_VISION:-1}
VISION_MAX_PATCHES=${VISION_MAX_PATCHES:-16384}
ROCM=${ROCM_PATH:-/opt/rocm}
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [--no-dflash2] [--no-capture] [--no-build] [--dry-run] [-- extra saber qwen4-serve args]

Environment variables:
  QWEN4_PACK          W4A8 + PLE pack directory (default: $PACK)
  QWEN4_DFLASH2_PACK  DFlash2 pack directory (default: $DFLASH2_PACK)
  HOST / PORT         Bind address (default: $HOST:$PORT)
  MAX_CTX             Max context length (default: $MAX_CTX)
  MAX_ROWS            Prefill chunk size (default: $MAX_ROWS)
  MAX_REQUESTS        Concurrent slots (default: $MAX_REQUESTS)
  PREFIX_CACHE_MIB    Device prefix cache budget MiB/rank (default: $PREFIX_CACHE_MIB)
  PLE_CACHE_MIB       Host PLE LRU row cache MiB on rank 0 (default: $PLE_CACHE_MIB)
  USE_DFLASH2         1 to enable DFlash2 block-8 drafter, 0 to disable (default: $USE_DFLASH2)
  LM_HEAD_W8          1 to quantize BF16 lm_head to Hadamard-32 W8A8 on-the-fly (default: $LM_HEAD_W8)
  DFLASH2_W8          1 to quantize DFlash2 layers to Hadamard-32 W8A8 on-the-fly (default: $DFLASH2_W8)
  DFLASH2_VOCAB       DFlash2 frequency-ranked draft vocab size, 0=full 248K (default: $DFLASH2_VOCAB)
  MOE_TOPK            Active routed MoE experts per token: 8 (stock), 16, or 4 (default: $MOE_TOPK)
  MOE_EQ4             1 to apply EMNLP 2026 Eq. 4 token-alpha router norm (default: $MOE_EQ4)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-dflash2) USE_DFLASH2=0; shift ;;
    --no-build) shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

CMD=(
  "$SABER" qwen4-serve
  --pack "$PACK"
  --prebuilt "$PREBUILT"
  --host "$HOST"
  --port "$PORT"
  --max-ctx "$MAX_CTX"
  --max-rows "$MAX_ROWS"
  --max-requests "$MAX_REQUESTS"
  --prefix-cache-mib "$PREFIX_CACHE_MIB"
  --ple-cache-mib "$PLE_CACHE_MIB"
  --ple-qd "$PLE_QD"
  --served-name "$SERVED_NAME"
)

has_extra_flag() {
  local wanted=$1 arg
  for arg in "${EXTRA_ARGS[@]}"; do
    case "$arg" in
      "$wanted"|"$wanted="*) return 0 ;;
    esac
  done
  return 1
}

if [[ "$MOE_TOPK" != "8" ]] && ! has_extra_flag --moe-topk; then
  CMD+=(--moe-topk "$MOE_TOPK")
fi

if [[ "$MOE_EQ4" == "1" ]] && ! has_extra_flag --moe-eq4; then
  CMD+=(--moe-eq4)
fi

if [[ "$LM_HEAD_W8" == "1" ]] && ! has_extra_flag --lm-head-w8; then
  CMD+=(--lm-head-w8)
fi

if [[ "$USE_DFLASH2" == "1" && -n "$DFLASH2_PACK" ]]; then
  CMD+=(--dflash2-pack "$DFLASH2_PACK")
  if [[ "$DFLASH2_W8" == "1" ]] && ! has_extra_flag --dflash2-w8; then
    CMD+=(--dflash2-w8)
  fi
  if [[ "$DFLASH2_VOCAB" != "0" ]] && ! has_extra_flag --dflash2-vocab; then
    CMD+=(--dflash2-vocab "$DFLASH2_VOCAB")
  fi
fi

if [[ "$USE_VISION" == "0" ]]; then
  CMD+=(--no-vision)
else
  CMD+=(--vision-max-patches "$VISION_MAX_PATCHES")
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [[ "$DRY_RUN" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

ulimit -c 0
exec env \
  HIP_VISIBLE_DEVICES="$HIP_DEVICES" \
  GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-3}" \
  CUDA_VISIBLE_DEVICES= \
  LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "${CMD[@]}"
