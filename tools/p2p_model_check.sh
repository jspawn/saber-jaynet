#!/usr/bin/env bash
# Compare the exact one-shot against the BF16 pull with a fixed Qwen4 input.
set -eo pipefail
cd "$(dirname "$0")/.."
source "${SABER_GPU_IDLE_SH:-$HOME/saber/tools/capture/gpu_idle.sh}"
pack=${P2P_PACK:-/mnt/nvme/models/fitq-qwen4/Qwen4-35B-A3B-FITQ-SaberOpt}
rows=${1:-2048}
[[ $rows =~ ^(512|1024|1152|1536|2048)$ ]] || exit 2
GPU_TIMEOUT=480
gpu_lock_run 0,1 -- podman run --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt label=disable -e HIP_VISIBLE_DEVICES=0,1 -e GPU_MAX_HW_QUEUES=3 \
  -e RUST_MIN_STACK=16777216 -v "$PWD:/work:ro" -v "$pack:/pack:ro" -w /work \
  --entrypoint /bin/bash localhost/saber-dev:rocm101 -ec '
  ulimit -s 65536
  python3 -c "import json;print(json.dumps([1000+i%53 for i in range($1)]))" >/tmp/input.json
  common=(target/release/saber engine --tp 2 --pack /pack --prompt-ids /tmp/input.json --hip-lib /opt/rocm/lib/libamdhip64.so.7)
  for mode in exact default; do
    unset SABER_ONE_PROC SABER_P2P_MODE
    if [[ $mode == exact ]]; then export SABER_P2P_MODE=exact; fi
    echo "=== $1 $mode"
    opts=(--fn-out /tmp/$mode --fn-trunk w8i-hc8-head --fn-kv-dtype int8 --fn-experts tp2 --fn-ple-resident --fn-mtp 0 --fn-decode 12 --fn-max-chunk 2048 --fn-row-sha --fn-repeat 4 --fn-conc 1)
    "${common[@]}" "${opts[@]}" > /tmp/$mode.log 2>&1 || { tail -20 /tmp/$mode.log; exit 1; }
    grep -q "fnworker: single-process dual-GPU TP=2 enabled" /tmp/$mode.log
    grep -Ei "wire calls|fnar |fnboot rank|fnar114b|^ok " /tmp/$mode.log | tail -15
  done
  python3 - <<PY
import json,glob,statistics
def read(mode):
    data=json.load(open(glob.glob("/tmp/"+mode+"/worker*rank0.json")[0]))
    print(mode,data["ar_calls"])
    assert data["ar_exact"] and data["ar_calls"]["wht6"]==0
    assert (data["ar_calls"]["sdma"]>0)==(mode=="default" and $1>=1152)
    passes=[data["runs"][f"conc1_pass{i}"][0] for i in range(4)]
    prompts=[r["prompts"][0] for r in passes]
    assert all(p["tokens"]==$1 and p["row_sha"] and all(p["row_sha"]) for p in prompts)
    print("warm median prefill ms",statistics.median(p["prefill_ms"] for p in prompts[1:]),
          "decode ms/step",statistics.median(r["ms_per_step_host"] for r in passes[1:]))
    return [(p["gen"],p["row_sha"]) for p in prompts]
a,b=map(read,["exact","default"])
assert a==b and all(x==a[0] for x in a), "token or logits mismatch"
print("Matching rows",sum(len(x[1]) for x in a))

PY
  echo "Qwen4 logits and tokens match"
' p2p "$rows"
