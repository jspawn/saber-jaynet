#!/usr/bin/env bash
# Run identical local math and code tasks with Qwen4 FITQ D-Flash 2.
set -euo pipefail
cd "$(dirname "$0")/.."
source "${SABER_GPU_IDLE_SH:-$HOME/saber/tools/capture/gpu_idle.sh}"
mkdir -p .cache
root=$(mktemp -d "$PWD/.cache/hc-quality.XXXXXXXX")
echo "Quality results in $root"
export PORT=${PORT:-18146} FN_SPEC=dflash2 SABER_P2P_MODE=sdma
export PACK=${P2P_PACK:-/mnt/nvme/models/fitq-qwen4/Qwen4-35B-A3B-FITQ-SaberOpt}
export SABER_IMAGE=${SABER_IMAGE:-localhost/saber-dev:rocm101}
export SABER_BIN="$PWD/target/release/saber"

quality_one() (
  local mode=$1
  export SABER_SHARED="$root/$mode" CNAME="saber-quality-${root##*.}-$mode"
  mkdir -p "$SABER_SHARED"
  export SABER_QW4_BF16_DU=0

  cleanup_quality() {
    podman stop --time 30 "$CNAME" >/dev/null || true
    podman logs "$CNAME" >"$SABER_SHARED/server.log" 2>&1 || true
    podman rm -f "$CNAME" >/dev/null || true
  }
  trap cleanup_quality EXIT
  bash tools/serve_qwen4.sh --fn-hc-backend "$mode" || exit 1
  python3 tools/hc_quality.py collect "$SABER_SHARED" "$PORT" || exit 1
)
quality_pair() {
  quality_one bf16 || return 1
  quality_one hc8 || return 1
  python3 tools/hc_quality.py report "$root"
}
gpu_lock_run 0,1 -- quality_pair
