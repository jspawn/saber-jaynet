#!/usr/bin/env bash
# Run only the P2P test binaries built by cargo, with the checkout mounted read-only.
set -eo pipefail
cd "$(dirname "$0")/.."
source "${SABER_GPU_IDLE_SH:-$HOME/saber/tools/capture/gpu_idle.sh}"
bins=()
for name in dma_wire_exact dma_wire_two_card dma_wire_fn_probe dma_wire_q27_probe; do
  exe=$(find target/release/deps -maxdepth 1 -type f -executable -name "$name-*" -printf '%T@ %p\n' | sort -rn | head -1 | cut -d' ' -f2-)
  [[ -n "$exe" ]] || { echo "Build $name with cargo test --release -p saber-hip --test $name --no-run" >&2; exit 1; }
  bins+=("$exe")
done
GPU_TIMEOUT=240
gpu_lock_run 0,1 -- podman run --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt label=disable -e HIP_VISIBLE_DEVICES=0,1 -v "$PWD:/work:ro" -w /work \
  --entrypoint /bin/bash localhost/saber-dev:rocm101 -ec \
  'for exe; do "$exe" --ignored --test-threads=1 --nocapture; done' p2p "${bins[@]}"
