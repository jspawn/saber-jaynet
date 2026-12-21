#!/usr/bin/env bash
# Score the same next tokens from the two TP2 vocabulary shards.
set -eo pipefail
cd "$(dirname "$0")/.."
source "${SABER_GPU_IDLE_SH:-$HOME/saber/tools/capture/gpu_idle.sh}"
pack=${P2P_PACK:-/mnt/nvme/models/fitq-qwen4/Qwen4-35B-A3B-FITQ-SaberOpt}
mkdir -p .cache
out=$(mktemp -d "$PWD/.cache/hc-distributions.XXXXXXXX")
echo "Distribution results in $out"
target/release/examples/hc_corpus "$pack" "${HC_CORPUS:-$HOME/pibench-local/corpus}" "$out"
gpu_lock_run 0,1 -- podman run --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt label=disable -e HIP_VISIBLE_DEVICES=0,1 -e GPU_MAX_HW_QUEUES=3 \
  -e RUST_MIN_STACK=16777216 -v "$PWD:/work:ro" -v "$pack:/pack:ro" -v "$out:/results" -w /work \
  --entrypoint /bin/bash localhost/saber-dev:rocm101 -ec '
  ulimit -s 65536
  for mode in bf16 hc8; do
    echo "=== $mode"
    target/release/saber engine --tp 2 --pack /pack --prompt-ids /results/inputs \
      --hip-lib /opt/rocm/lib/libamdhip64.so.7 --fn-out /tmp/$mode --fn-trunk w8i-hc8-head \
      --fn-hc-backend "$mode" --fn-kv-dtype int8 --fn-experts tp2 --fn-ple-resident \
      --fn-mtp 0 --fn-decode 257 --fn-max-chunk 2048 --fn-row-sha --fn-repeat 1 --fn-conc 1 \
      --fn-teacher-dir /results/$mode >/results/$mode.log 2>&1 || { tail -20 /results/$mode.log; exit 1; }
    grep "fnmix rank0:.*backend $mode," /results/$mode.log
    cp /tmp/$mode/worker*rank0.json /results/$mode.json
  done
'
python3 tools/hc_distributions.py "$out"
