#!/usr/bin/env bash
# Qwen4 TP2 fixed-token GDN state, logits, and greedy decode comparison.
set -eo pipefail
cd "$(dirname "$0")/.."
source "${SABER_GPU_IDLE_SH:-$HOME/saber/tools/capture/gpu_idle.sh}"
pack=${P2P_PACK:-/mnt/nvme/models/fitq-qwen4/Qwen4-35B-A3B-FITQ-SaberOpt}
rows=${1:-8192}
if [[ $rows == replay ]]; then
  exe=$(find target/release/deps -type f -executable -name 'gdn_state-*' -printf '%T@ %p\n' | sort -rn | head -1 | cut -d' ' -f2-)
  [[ -n "$exe" ]] || { echo "Build with cargo test --release -p saber-hip --test gdn_state --no-run" >&2; exit 1; }
  GPU_TIMEOUT=120
  gpu_lock_run 0 -- podman run --device /dev/kfd --device /dev/dri --group-add keep-groups \
    --security-opt label=disable -e HIP_VISIBLE_DEVICES=0 -v "$PWD:/work:ro" -w /work \
    --entrypoint "/work/$exe" localhost/saber-dev:rocm101 --ignored --nocapture
  exit
fi
[[ $rows =~ ^(512|1024|2048|4096|8192|16384)$ ]] || exit 2
mkdir -p .cache
out=$(mktemp -d "$PWD/.cache/gdn.XXXXXXXX")
echo "GDN results in $out"
GPU_TIMEOUT=600
gpu_lock_run 0,1 -- podman run --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt label=disable -e HIP_VISIBLE_DEVICES=0,1 -e GPU_MAX_HW_QUEUES=3 \
  -e RUST_MIN_STACK=16777216 -v "$PWD:/work:ro" -v "$pack:/pack:ro" -v "$out:/results" -w /work \
  --entrypoint /bin/bash localhost/saber-dev:rocm101 -ec '
  ulimit -s 65536
  python3 -c "import json,random;random.seed(42); print(json.dumps([random.randrange(1000,32000) for _ in range($1)]))" >/tmp/input.json
  for mode in f16 f32; do
    echo "=== $1 $mode"
    opts=()
    if [[ $mode == f32 ]]; then opts+=(--fn-gdn-state-f32); fi
    target/release/saber engine --tp 2 --pack /pack --prompt-ids /tmp/input.json \
      --hip-lib /opt/rocm/lib/libamdhip64.so.7 --fn-out /tmp/$mode --fn-trunk w8i-hc8-head \
      --fn-kv-dtype int8 --fn-experts tp2 --fn-ple-resident --fn-mtp 0 --fn-decode 32 \
      --fn-max-chunk 2048 --fn-chunk 512 --fn-row-sha --fn-repeat 1 --fn-conc 1 \
      --fn-dump --fn-tap-layer 0 "${opts[@]}" >/results/$mode.log 2>&1 || { tail -15 /results/$mode.log; exit 1; }
    mkdir /results/$mode
    cp /tmp/$mode/worker*rank0.json /results/$mode/run.json
    cp /tmp/$mode/capture/*/*/logits_last.npy /results/$mode/
    cp /tmp/$mode/taps/*/*/rank0/*_{ht,h0,g,beta,v,k}.bin /results/$mode/
  done
' gdn "$rows"
OPENBLAS_NUM_THREADS=1 python3 tools/gdn_compare.py "$out" "$pack"
