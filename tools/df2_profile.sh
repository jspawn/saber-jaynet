#!/usr/bin/env bash
# Collect paired single-client Qwen4 FITQ D-Flash 2 step traces.
set -euo pipefail
cd "$(dirname "$0")/.."
source "${SABER_GPU_IDLE_SH:-$HOME/saber/tools/capture/gpu_idle.sh}"
mkdir -p .cache
root=$(mktemp -d "$PWD/.cache/df2-profile.XXXXXXXX")
echo "Profiles in $root"
export SABER_GRAPH_SYMBOLS=1
export PORT=${PORT:-18146} FN_SPEC=dflash2 SABER_P2P_MODE=sdma
export PACK=${P2P_PACK:-/mnt/nvme/models/fitq-qwen4/Qwen4-35B-A3B-FITQ-SaberOpt}
export SABER_IMAGE=${SABER_IMAGE:-localhost/saber-dev:rocm101}
export SABER_BIN="$PWD/target/release/saber"

profile_one() (
  local mode=$1
  export SABER_SHARED="$root/$mode" CNAME="saber-df2-${root##*.}-$mode"
  mkdir -p "$SABER_SHARED"
  export SABER_QW4_TREE_FRONT=0 SABER_QW4_FRONT10=0
  if [[ $mode == attention || $mode == both ]]; then export SABER_QW4_TREE_FRONT=1; fi
  if [[ $mode == front10 || $mode == both ]]; then export SABER_QW4_FRONT10=1; fi
  export SABER_QW4_BF16_DU=0 SABER_QW4_BF16_TILE=0
  if [[ $mode == tiled ]]; then export SABER_QW4_BF16_TILE=1; fi
  if [[ $mode != split ]]; then export SABER_QW4_BF16_DU=1; fi
  if [[ $mode == stall-* ]]; then
    export SABER_TREE_SHMEM=0 SABER_TREE_SETTLE=0
    if [[ $mode == stall-tree ]]; then export SABER_TREE_SHMEM=1; fi
    if [[ $mode == stall-settle ]]; then export SABER_TREE_SETTLE=1; fi
  fi
  cleanup_profile() {
    if [[ ${SABER_DF2_MONITOR:-1} == 1 || $mode == stall-* ]]; then
      podman logs --timestamps "$CNAME" >"$SABER_SHARED/timed.log" 2>&1 || true
    fi
    podman stop --time 30 "$CNAME" >/dev/null || true
    podman logs "$CNAME" >"$SABER_SHARED/server.log" 2>&1 || true
    podman rm -f "$CNAME" >/dev/null || true
  }
  trap cleanup_profile EXIT
  local extra=()
  case $mode in
    stall-small) extra+=(--fn-prefix-tree-ram-gib 0.5) ;;
    stall-shmem) extra+=(--fn-pinned-pages shmem) ;;
    stall-collapse) extra+=(--fn-pinned-pages huge-collapse) ;;
  esac
  bash tools/serve_qwen4.sh --fn-hc-backend bf16 --fn-step-trace "$SABER_SHARED/steps.jsonl" "${extra[@]}" || exit 1
  if [[ ${SABER_DF2_MONITOR:-1} == 1 || $mode == stall-* ]]; then
    python3 tools/df2_stalls.py collect "$SABER_SHARED" "$PORT" "$CNAME" || exit 1
  else
    python3 tools/df2_profile.py collect "$SABER_SHARED" "$PORT" || exit 1
  fi
)
profile_pair() {
  local order=("$first" "$second")
  for mode in "${order[@]}"; do
    profile_one "$mode" || return 1
  done
  if [[ ${SABER_DF2_MONITOR:-1} == 1 || $first == stall-* ]]; then
    python3 tools/df2_stalls.py report "$root" || return 1
  fi
  if [[ $first != stall-* ]]; then
    python3 tools/df2_profile.py report "$root"
  fi
}
case ${1:-split-first} in
  stall-tree) first=stall-now; second=stall-tree ;;
  stall-settle) first=stall-settle; second=stall-now ;;
  stalls) first=stall-now; second=stall-delay ;;
  stall-size) first=stall-small; second=stall-now ;;
  stall-shmem) first=stall-now; second=stall-shmem ;;
  stall-collapse) first=stall-collapse; second=stall-now ;;
  optimized) first=split; second=both ;;
  optimized-first) first=both; second=split ;;
  split-first) first=split; second=fused ;;
  fused-first) first=fused; second=split ;;
  tiled|attention|front10|both) first=fused; second=$1 ;;
  tiled-first|attention-first|front10-first|both-first) first=${1%-first}; second=fused ;;
  *) echo "Expected optimized[-first], split-first, fused-first, tiled[-first], front10[-first], both[-first], attention[-first], stalls, stall-tree, stall-settle, stall-size, stall-shmem or stall-collapse" >&2; exit 2 ;;
esac
gpu_lock_run 0,1 -- profile_pair
