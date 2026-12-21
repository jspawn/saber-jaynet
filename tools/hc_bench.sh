#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source "${SABER_GPU_IDLE_SH:-$HOME/saber/tools/capture/gpu_idle.sh}"
mode=${1:-bf16}
export SABER_QW4_BF16_DU=0
case "$mode" in
  optimized) flags=(--fn-hc-backend bf16); export SABER_QW4_BF16_DU=1 SABER_QW4_FRONT10=1 SABER_QW4_TREE_FRONT=1 SABER_QW4_BF16_TILE=0 SABER_GRAPH_SYMBOLS=1 ;;
  fused) flags=(--fn-hc-backend bf16); export SABER_QW4_BF16_DU=1 ;;
  native|bf16|hc8) flags=(--fn-hc-backend "$mode") ;;
  native_f32) flags=(--fn-hc-backend native --fn-gdn-state-f32) ;;
  *) exit 2 ;;
esac
run_qwen_benchmark() (
  mkdir -p .cache
  SABER_SHARED=$(mktemp -d "$PWD/.cache/hc-bb-$mode.XXXXXXXX")
  export SABER_SHARED PORT=${PORT:-18146} CNAME="saber-hc-${SABER_SHARED##*.}"
  export SABER_IMAGE=${SABER_IMAGE:-localhost/saber-dev:rocm101} SABER_BIN="$PWD/target/release/saber"
  export PACK=${P2P_PACK:-/mnt/nvme/models/fitq-qwen4/Qwen4-35B-A3B-FITQ-SaberOpt} FN_SPEC=dflash2 SABER_P2P_MODE=sdma
  echo "$SABER_SHARED"
  trap 'podman logs "$CNAME" >"$SABER_SHARED/server.log" 2>&1; podman rm -f "$CNAME" >/dev/null' EXIT
  bash tools/serve_qwen4.sh "${flags[@]}" || exit 1
  if [[ $mode == fused || $mode == optimized ]]; then
    podman logs "$CNAME" >"$SABER_SHARED/boot.log" 2>&1 || exit 1
    grep -q "fnmix fused BF16" "$SABER_SHARED/boot.log" || { echo "Fused BF16 was not selected" >&2; exit 1; }
  fi
  if [[ $mode == optimized ]]; then
    for symbol in "backend bf16, final bf16" moe_front_e256_nw16_s4_dpp fn_attnfuse_front_h256_i8; do
      grep -q "$symbol" "$SABER_SHARED/boot.log" || { echo "Missing $symbol in graph capture" >&2; exit 1; }
    done
  fi
  model=$(curl -fsS http://localhost:$PORT/v1/models | python3 -c 'import sys,json;print(json.load(sys.stdin)["data"][0]["id"])') || exit 1
  curl -s localhost:$PORT/metrics >"$SABER_SHARED/before"
  PYTHONUNBUFFERED=1 betterbench run --no-update-check --endpoint http://localhost:$PORT/v1 --model "$model" --quick --decode --out "$SABER_SHARED/quick.json" 2>&1 | tee "$SABER_SHARED/bench.log" || exit 1
  curl -s localhost:$PORT/metrics >"$SABER_SHARED/after"
)
gpu_lock_run 0,1 -- run_qwen_benchmark
