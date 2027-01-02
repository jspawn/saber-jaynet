#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SABER="${SABER_BIN:-$ROOT/target/release/saber}"
PREBUILT="${PREBUILT:-$ROOT/prebuilt/gfx1201}"
NVME="${SABER_NVME:-/srv/models/saber-models}"
SHARED="${SABER_SHARED:-$ROOT/.cache}"
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8090}
SERVED_NAME=${SERVED_NAME:-qwen4-35b-a3b}
ROCM=${ROCM_PATH:-/opt/rocm}
HIP_LIB=${HIP_LIB:-$ROCM/lib/libamdhip64.so.7}
DRY_RUN=0
BUILD=0
TP_ARG=""
EXTRA_ARGS=()

is_fitq_src() {
  local p="$1"
  [[ -f "$p" && ( "${p,,}" == *.fitq || "${p##*/}" == fitq_manifest.json ) ]] && return 0
  [[ -d "$p" && ! -f "$p/manifest.json" && -f "$p/fitq_manifest.json" ]] && return 0
  [[ -d "$p" && ! -f "$p/manifest.json" ]] && compgen -G "$p/*.fitq" >/dev/null && return 0
  return 1
}

is_exl3_src() {
  local p="$1"
  [[ -d "$p" && ! -f "$p/manifest.json" && -f "$p/config.json" ]] \
    && grep -q '"quant_method"[[:space:]]*:[[:space:]]*"exl3"' "$p/config.json" 2>/dev/null \
    && return 0
  return 1
}

usage() {
  cat <<'EOF'
Usage: serve_qwen4_native.sh [--tp 1|2] [--no-dflash2] [--no-build] [--dry-run] [-- extra args]

Automatically selects:
  - Upstream native FITQ / EXL3 engine (`saber engine`, TP=1 or TP=2, 1M ctx, D-Flash 2, vision)
    when PACK / QWEN4_PACK points to FITQ 1.0, FITQ 2.0 or an EXL3 directory (or default FITQ pack exists).
  - Legacy JayNet W4A8/MACaQ server (`saber qwen4-serve`, TP=2) for legacy Saber packs.

Environment variables (shared):
  QWEN4_PACK / PACK       Target model directory or .fitq file
  QWEN4_DFLASH2_PACK / FN_DRAFT_PACK  D-Flash 2 drafter directory or .fitq file
  HOST / PORT             Bind address (default: 127.0.0.1:8090)
  TP                      Tensor-parallel degree for FITQ/EXL3: 1 or 2
  HIP_DEVICES / DEVICE    GPU indices (TP=2: 0,1; TP=1: single card index)
  MAX_CTX                 Max context length (FITQ default: 1048576; legacy: 262144)
  SERVED_NAME             Served OpenAI model ID
  USE_DFLASH2             1 to enable D-Flash 2 drafter, 0 to disable (default: 1)
  USE_VISION / FN_VISION  Vision mode (FITQ default: lazy; 0 -> off)
  SABER_ONE_PROC          1 for single-process TP=2 on FITQ/EXL3 (default: 1)
EOF
}

USE_DFLASH2=${USE_DFLASH2:-1}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tp) TP_ARG="${2:?--tp needs 1 or 2}"; shift 2 ;;
    --tp=) echo "--tp needs 1 or 2" >&2; exit 2 ;;
    --tp=*) TP_ARG="${1#*=}"; shift ;;
    --no-dflash2) USE_DFLASH2=0; shift ;;
    --no-build) BUILD=0; shift ;;
    --build) BUILD=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

has_extra_flag() {
  local wanted=$1 arg
  for arg in "${EXTRA_ARGS[@]}"; do
    case "$arg" in
      "$wanted"|"$wanted="*) return 0 ;;
    esac
  done
  return 1
}

if [[ -n "${QWEN4_PACK:-}" ]]; then
  PACK="$QWEN4_PACK"
elif [[ -n "${PACK:-}" ]]; then
  PACK="$PACK"
elif [[ -d "$NVME/models/fitq-qwen4/Qwen4-35B-A3B-FITQ" ]]; then
  PACK="$NVME/models/fitq-qwen4/Qwen4-35B-A3B-FITQ"
else
  PACK="$NVME/saber-packs/qwen4-35b-a3b-mxfp4-w4a8"
fi

if is_fitq_src "$PACK" || is_exl3_src "$PACK"; then
  if has_extra_flag --no-capture; then
    echo "--no-capture is unsupported on the FlashNext backend" >&2
    exit 2
  fi
  # ------------------------------------------------------------------ Upstream FITQ / EXL3 engine
  TP="${TP_ARG:-${TP:-}}"
  if [[ -z "$TP" ]]; then
    if [[ -z "${HIP_DEVICES:-}" && ( -n "${DEVICE:-}" || -n "${GPU:-}" ) ]]; then
      TP=1
    else
      TP=2
    fi
  fi
  if [[ "$TP" == "1" ]]; then
    HIP_DEVS="${DEVICE:-${GPU:-${HIP_DEVICES:-0}}}"
    [[ "$HIP_DEVS" =~ ^[0-9]+$ ]] || { echo "TP=1 needs a single GPU index (got $HIP_DEVS)" >&2; exit 2; }
    FN_EXPERTS="${FN_EXPERTS:-ep}"
    FN_ELASTIC_KV_MAX="${FN_ELASTIC_KV_MAX:-0}"
  elif [[ "$TP" == "2" ]]; then
    HIP_DEVS="${HIP_DEVICES:-0,1}"
    [[ "$HIP_DEVS" =~ ^[0-9]+,[0-9]+$ ]] || { echo "TP=2 needs two GPU indices (got $HIP_DEVS)" >&2; exit 2; }
    FN_EXPERTS="${FN_EXPERTS:-tp2}"
    FN_ELASTIC_KV_MAX="${FN_ELASTIC_KV_MAX:-4.0}"
  else
    echo "TP must be 1 or 2 (got $TP)" >&2
    exit 2
  fi

  FN_TRUNK="${FN_TRUNK:-w8i-hc8-head}"
  if [[ -z "${FN_KV:-}" ]]; then
    if [[ -f "$PACK/kv_scales.json" ]]; then
      FN_KV=fp8
    else
      FN_KV=int8
    fi
  fi
  MAX_CTX="${MAX_CTX:-1048576}"
  FN_OUT="${FN_OUT:-$SHARED/serve-qwen4-tp${TP}/run}"
  KV_DIR="${FN_KV_DIR:-$NVME/saber-kv}"
  FN_MTP="${FN_MTP:-auto}"
  FN_MTP_EXPERTS="${FN_MTP_EXPERTS:-auto}"
  FN_SPEC="${FN_SPEC:-auto}"
  FN_THINKING="${FN_THINKING:-on}"

  DRAFT_PACK="${FN_DRAFT_PACK-${QWEN4_DFLASH2_PACK-}}"
  if [[ -z "${FN_DRAFT_PACK+x}" && -z "${QWEN4_DFLASH2_PACK+x}" ]]; then
    if [[ -d "$NVME/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-FITQ-t6" ]]; then
      DRAFT_PACK="$NVME/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-FITQ-t6"
    fi
  fi

  ENGINE_ARGS=()
  if [[ "${FN_AGENT_DEFAULTS:-1}" == "1" ]]; then
    DEFAULTS=(
      --fn-kv-lazy 1024
      --fn-prefill-yield 1
      --fn-ring-idle ''
      --spec-couple on
    )
    for ((i = 0; i < ${#DEFAULTS[@]}; i += 2)); do
      flag="${DEFAULTS[i]}"
      val="${DEFAULTS[i + 1]}"
      has_extra_flag "$flag" && continue
      if [[ "$flag" == "--fn-kv-lazy" ]] && has_extra_flag --fn-kv-ram-gib; then
        continue
      fi
      ENGINE_ARGS+=("$flag")
      [[ -z "$val" ]] || ENGINE_ARGS+=("$val")
    done
  fi

  if ! has_extra_flag --fn-ple-resident; then
    ENGINE_ARGS+=(--fn-ple-resident)
  fi
  if is_exl3_src "$PACK" && ! has_extra_flag --fn-hc-backend; then
    ENGINE_ARGS+=(--fn-hc-backend bf16)
  fi
  if ! has_extra_flag --fn-thinking; then
    ENGINE_ARGS+=(--fn-thinking "$FN_THINKING")
  fi
  if ! has_extra_flag --fn-max-ctx; then
    ENGINE_ARGS+=(--fn-max-ctx "$MAX_CTX")
  fi
  if ! has_extra_flag --fn-kv-dir; then
    ENGINE_ARGS+=(--fn-kv-dir "$KV_DIR")
  fi
  if ! has_extra_flag --fn-vision; then
    if [[ "${USE_VISION:-1}" == "0" ]]; then
      ENGINE_ARGS+=(--fn-vision off)
    else
      ENGINE_ARGS+=(--fn-vision "${FN_VISION:-lazy}")
    fi
  fi

  if [[ "$USE_DFLASH2" == "0" || "$FN_SPEC" == "off" ]]; then
    FN_MTP=0
  elif [[ "$FN_SPEC" == "auto" || "$FN_SPEC" == "dflash2" ]] \
      && ! has_extra_flag --fn-spec && ! has_extra_flag --fn-mtp; then
    if [[ -n "$DRAFT_PACK" ]] && { [[ -f "$DRAFT_PACK/manifest.json" ]] || is_fitq_src "$DRAFT_PACK"; }; then
      FN_MTP=0
      ENGINE_ARGS+=(--fn-spec dflash2 --fn-draft-pack "$DRAFT_PACK")
    fi
  fi

  CMD=(
    "$SABER" engine
    --pack "$PACK"
    --fn-trunk "$FN_TRUNK"
    --fn-kv-dtype "$FN_KV"
    --fn-vram-elastic-kv-max-gib "$FN_ELASTIC_KV_MAX"
    --fn-experts "$FN_EXPERTS"
    --fn-mtp "$FN_MTP"
    --fn-mtp-experts "$FN_MTP_EXPERTS"
    --tp "$TP"
    --hip-lib "$HIP_LIB"
    --prebuilt "$PREBUILT"
    --fn-out "$FN_OUT"
    --fn-serve "$PORT"
    --fn-host "$HOST"
    --fn-served-name "$SERVED_NAME"
    "${ENGINE_ARGS[@]}"
  )
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'HIP_VISIBLE_DEVICES=%q SABER_ONE_PROC=%q SABER_NVME=%q ' \
      "$HIP_DEVS" "${SABER_ONE_PROC:-1}" "$NVME"
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
  fi

  if [[ "$BUILD" == "1" ]]; then
    (cd "$ROOT" && cargo build --release -p saber-cli)
  fi
  [[ -x "$SABER" ]] || { echo "no executable release binary at $SABER" >&2; exit 1; }
  [[ -f "$HIP_LIB" ]] || { echo "missing $HIP_LIB" >&2; exit 1; }
  [[ -d "$PREBUILT" ]] || { echo "missing prebuilt kernel directory $PREBUILT" >&2; exit 1; }
  mkdir -p "$FN_OUT" "$KV_DIR"

  ulimit -c 0
  ulimit -Sn 65536 2>/dev/null || true
  ENV_ARGS=(
    HIP_VISIBLE_DEVICES="$HIP_DEVS"
    GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-3}"
    SABER_ONE_PROC="${SABER_ONE_PROC:-1}"
    SABER_P2P_MODE="${SABER_P2P_MODE:-sdma}"
    SABER_QW4_BF16_DU="${SABER_QW4_BF16_DU:-1}"
    SABER_QW4_TREE_FRONT="${SABER_QW4_TREE_FRONT:-1}"
    SABER_TREE_SHMEM="${SABER_TREE_SHMEM:-0}"
    SABER_TREE_SETTLE="${SABER_TREE_SETTLE:-0}"
    SABER_QW4_FRONT10="${SABER_QW4_FRONT10:-1}"
    SABER_QW4_BF16_TILE="${SABER_QW4_BF16_TILE:-0}"
    SABER_NVME="$NVME"
    CUDA_VISIBLE_DEVICES=
    TOKENIZERS_PARALLELISM=false
    PYTHONDONTWRITEBYTECODE=1
    LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  )
  for var in SABER_DF2_REP_BODY SABER_PF_HC_SP SABER_PF_SP_SLICES \
             SABER_PREFILL_BATCH SABER_TREE_B2 SABER_PF_SDMA_PULL \
             SABER_GRAPH_SYMBOLS SABER_TQD_R512_FUSED; do
    [[ -z "${!var:-}" ]] || ENV_ARGS+=("$var=${!var}")
  done
  echo "== starting native Qwen4 FITQ on $HOST:$PORT (TP=$TP, HIP_VISIBLE_DEVICES=$HIP_DEVS, ONE_PROC=${SABER_ONE_PROC:-1})" >&2
  exec env "${ENV_ARGS[@]}" "${CMD[@]}"
fi

# ------------------------------------------------------------------ Legacy JayNet qwen4-serve path
DFLASH2_PACK="${QWEN4_DFLASH2_PACK-$NVME/saber-packs/qwen4-35b-a3b-dflash2}"
HIP_DEVICES=${HIP_DEVICES:-0,1}
MAX_CTX=${MAX_CTX:-262144}
MAX_ROWS=${MAX_ROWS:-2048}
MAX_REQUESTS=${MAX_REQUESTS:-2}
PREFIX_CACHE_MIB=${PREFIX_CACHE_MIB:-8192}
PLE_CACHE_MIB=${PLE_CACHE_MIB:-4096}
PLE_QD=${PLE_QD:-32}
LM_HEAD_W8=${LM_HEAD_W8:-1}
DFLASH2_W8=${DFLASH2_W8:-1}
DFLASH2_VOCAB=${DFLASH2_VOCAB:-98304}
MOE_TOPK=${MOE_TOPK:-8}
MOE_EQ4=${MOE_EQ4:-0}
USE_VISION=${USE_VISION:-1}
VISION_MAX_PATCHES=${VISION_MAX_PATCHES:-16384}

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

if [[ "$BUILD" == "1" ]]; then
  (cd "$ROOT" && cargo build --release -p saber-cli)
fi
[[ -x "$SABER" ]] || { echo "no executable release binary at $SABER" >&2; exit 1; }
[[ -f "$HIP_LIB" ]] || { echo "missing $HIP_LIB" >&2; exit 1; }
[[ -d "$PREBUILT" ]] || { echo "missing prebuilt kernel directory $PREBUILT" >&2; exit 1; }

ulimit -c 0
ulimit -Sn 65536 2>/dev/null || true
exec env \
  HIP_VISIBLE_DEVICES="$HIP_DEVICES" \
  GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-3}" \
  CUDA_VISIBLE_DEVICES= \
  LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "${CMD[@]}"
