#!/usr/bin/env bash
# Compare Qwen4 FITQ mixer backends on a fixed prompt and check every logit row.
set -eo pipefail
cd "$(dirname "$0")/.."
source "${SABER_GPU_IDLE_SH:-$HOME/saber/tools/capture/gpu_idle.sh}"
pack=${P2P_PACK:-/mnt/nvme/models/fitq-qwen4/Qwen4-35B-A3B-FITQ-SaberOpt}
GPU_TIMEOUT=600
if [[ ${1:-} == weights || ${1:-} == fused || ${1:-} == front10 || ${1:-} == tree-attention ]]; then
  test_name=mixer_weights_match_cpu
  if [[ $1 == tree-attention ]]; then test_name=tree_attention_matches_split; fi
  if [[ $1 == front10 ]]; then test_name=front10_matches_split; fi
  if [[ $1 == fused ]]; then test_name=fused_bf16_matches_split; fi
  exe=$(find target/release/deps -type f -executable -name 'hc_fitq-*' -printf '%T@ %p\n' | sort -rn | head -1 | cut -d' ' -f2-)
  [[ -n "$exe" ]] || { echo "Build with cargo test --release -p saber-mem --test hc_fitq --no-run" >&2; exit 1; }
  mounts=()
  if [[ $1 == fused && -n ${2:-} ]]; then
    # Test a candidate without replacing the shipped code object.
    obj=$(realpath "$2/flashnext_hc141_qw4.hsaco")
    [[ -f $obj ]] || exit 1
    mounts=(-v "$obj:/work/prebuilt/gfx1201/flashnext_hc141_qw4.hsaco:ro")
    echo "Testing $obj"
  fi
  gpu_lock_run 0 -- podman run --device /dev/kfd --device /dev/dri --group-add keep-groups \
    --security-opt label=disable -e HIP_VISIBLE_DEVICES=0 -v "$PWD:/work:ro" "${mounts[@]}" -v "$pack:/pack:ro" -w /work \
    --entrypoint "/work/$exe" localhost/saber-dev:rocm101 --ignored --nocapture --exact "$test_name"
  exit
fi
rows=${1:-2048}
modes="native bf16 hc8 native_f32 bf16_f32"
if [[ ${2:-} == fused || ${2:-} == tiled ]]; then modes="bf16 fused bf16_f32 fused_f32"; fi
[[ $rows =~ ^(512|2048)$ ]] || exit 2
mkdir -p .cache
out=$(mktemp -d "$PWD/.cache/hc.XXXXXXXX")
echo "HC results in $out"
gpu_lock_run 0,1 -- podman run --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt label=disable -e HC_VARIANT="${2:-}" -e HIP_VISIBLE_DEVICES=0,1 -e GPU_MAX_HW_QUEUES=3 \
  -e RUST_MIN_STACK=16777216 -v "$PWD:/work:ro" -v "$pack:/pack:ro" -v "$out:/results" -w /work \
  --entrypoint /bin/bash localhost/saber-dev:rocm101 -ec '
  ulimit -s 65536
  python3 -c "import json,random;random.seed(42);print(json.dumps([random.randrange(1000,32000) for _ in range($1)]))" >/tmp/input.json
  if [[ $HC_VARIANT == tiled ]]; then export SABER_QW4_BF16_TILE=1; fi
  for mode in $2; do
    backend=${mode%_f32}
    export SABER_QW4_BF16_DU=0
    if [[ $backend == fused ]]; then backend=bf16; export SABER_QW4_BF16_DU=1; fi
    echo "=== $1 $mode"
    opts=()
    if [[ $mode == *_f32 ]]; then opts+=(--fn-gdn-state-f32); fi
    if [[ $1 == 512 ]]; then opts+=(--fn-dump); fi
    target/release/saber engine --tp 2 --pack /pack --prompt-ids /tmp/input.json \
      --hip-lib /opt/rocm/lib/libamdhip64.so.7 --fn-out /tmp/$mode --fn-trunk w8i-hc8-head \
      --fn-hc-backend "$backend" --fn-kv-dtype int8 --fn-experts tp2 --fn-ple-resident \
      --fn-mtp 0 --fn-decode 12 --fn-max-chunk 2048 --fn-row-sha --fn-repeat 4 --fn-conc 1 \
      "${opts[@]}" >/results/$mode.log 2>&1 || { tail -15 /results/$mode.log; exit 1; }
    grep "fnmix rank0:.*backend $backend," /results/$mode.log
    if [[ $mode == fused* ]]; then grep "fnmix fused BF16" /results/$mode.log; fi
    if [[ $mode == fused* && $HC_VARIANT == tiled ]]; then grep -q "qw4_hc_du_tile_" /results/$mode.log; fi
    cp /tmp/$mode/worker*rank0.json /results/$mode.json
    if [[ $1 == 512 ]]; then cp /tmp/$mode/capture/*/*/logits_last.npy /results/$mode.npy; fi
  done
' hc "$rows" "$modes"
python3 tools/hc_compare.py "$out"
