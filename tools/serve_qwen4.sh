#!/usr/bin/env bash
# Boot Saber's served Qwen4-35B-A3B (QW4-WP6c; the same form as tools/serve_flashnext.sh) for a client to point at.
#
#   tools/serve_qwen4.sh            # build the release binary in the dev image, then serve on :8080
#   tools/serve_qwen4.sh --no-build # reuse the last container build
#   tools/serve_qwen4.sh stop       # stop the server container
#   PORT=8100 tools/serve_qwen4.sh  # another port
#   SABER_BIN=/path/to/frozen/saber tools/serve_qwen4.sh   # serve THAT binary (mounted read-only; implies --no-build;
#                                                            the holds' frozen-binary law)
#
# Any extra arguments after the subcommand are passed to `saber engine` (e.g. --fn-thinking off).
# The server is OpenAI-compatible: /v1/models, /v1/chat/completions, /v1/completions.
# Logs: podman logs -f saber-qwen4-serve. Refuses to start while another Saber server holds the cards.
#
# The chat plane is the CHECKPOINT's (QW4-WP5): Qwen4 encodes its prompts with its own
# encoder (segment ids over tiktoken.model; `reasoning_effort` xhigh|high|low|off, `preserve_thinking`), the
# reply parser reads reasoning to `</think>` (the response field is `reasoning`) and the model's tool detector.
# No Jinja is rendered: the checkpoint's tokenizer-compat template does not give the model's ids (WP5).
#
# Defaults (QW4-WP6b): the plain boot (no profile / stage flags: the expert tier is
# COMPLETE, 10,240 of 10,240 records resident, so the ring and the warm-start profile stand down by name),
# the W8 trunk + fp8 HC mixers + W8 head (`w8-hc8-head`, Flash-Next's served trunk), the routed experts TP-split
# (`tp2`, MACaQ int4 from the pack), MTP auto with the slab4 MTP experts (QW4-WP6e: FN_MTP_EXPERTS=auto ->
# slab4 under tp2, the pack's `mtp_x4` MXFP4 records, 0.20 GiB a rank vs bf16's 0.75; FN_MTP_EXPERTS=bf16 = the
# control: a drafter-only numerics change, the target's tokens equal by construction), fp8 KV (QW4-KV8: e4m3 at
# the pack's calibrated kv_scales.json, the MTP layer bf16; FN_KV=bf16 = the control).
#
# Context (QW4-WP6c): the checkpoint's 1,048,576 positions (`max_position_embeddings`), served by FN51's admission
# by reservation over the pinned RAM slab (one max-context request + one 10,240 beside it, or many short ones;
# a request past the max context is REFUSED by name). MAX_CTX=262144 = the smaller boot.
# Agent-load defaults (Flash-Next's LR-F/G/K/N set, FN_AGENT_DEFAULTS=0 for none): --fn-kv-lazy 1024,
# --fn-prefill-yield 1, --fn-ring-idle, --spec-couple on (the prefix tree RAM tier auto-sizes safely
# from host RAM up to 4.5 GiB/rank). Flash-Next's
# `--fn-kv-admit-slab-tokens 338592` is NOT carried: it is Flash-Next's host-RAM number; the Qwen4 slab is the
# FN51e law at MAX_CTX. A flag you pass wins.
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
. "$REPO/tools/lib/container.sh"   # CTR = podman or docker (SABER_CONTAINER=docker to force)
IMG=${SABER_IMAGE:-localhost/saber-dev:latest}
SHARED=${SABER_SHARED:-$HOME/saber-cache}
NVME=${SABER_NVME:-/mnt/nvme}
PORT=${PORT:-8080}
if [ -z "${PACK+x}" ]; then
  if [ -d "$NVME/models/fitq-qwen4/Qwen4-35B-A3B-FITQ" ]; then
    PACK="$NVME/models/fitq-qwen4/Qwen4-35B-A3B-FITQ"
  elif [ -d "$NVME/models/fitq-qwen4/Qwen4-35B-A3B-FITQ-SaberOpt" ]; then
    PACK="$NVME/models/fitq-qwen4/Qwen4-35B-A3B-FITQ-SaberOpt"
  else
    PACK="$NVME/saber-packs/qwen4-35b-macaq-tp2-trunk8"
  fi
fi
TP=${TP:-2}
FN_TRUNK_SET=${FN_TRUNK+1}
FN_TRUNK=${FN_TRUNK:-w8-hc8-head}
FN_KV_SET=${FN_KV+1}
FN_KV=${FN_KV:-fp8}
FN_ELASTIC_KV_MAX_SET=${FN_ELASTIC_KV_MAX+1}
FN_ELASTIC_KV_MAX=${FN_ELASTIC_KV_MAX:-4.0}
FN_EXPERTS_SET=${FN_EXPERTS+1}
FN_EXPERTS=${FN_EXPERTS:-tp2}
FN_SPEC=${FN_SPEC:-auto}
if [ -z "${FN_DRAFT_PACK+x}" ]; then
  if [ -d "$NVME/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-FITQ-t6" ]; then
    FN_DRAFT_PACK="$NVME/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-FITQ-t6"
  elif [ -d "$NVME/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-incoai-FITQ-t6" ]; then
    FN_DRAFT_PACK="$NVME/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-incoai-FITQ-t6"
  else
    FN_DRAFT_PACK="$NVME/saber-packs/qwen4-dflash2-incoai-w8"
  fi
fi
FN_MTP_SET=${FN_MTP+1}
FN_MTP=${FN_MTP:-auto}
FN_MTP_EXPERTS=${FN_MTP_EXPERTS:-auto}
MAX_CTX=${MAX_CTX:-1048576}
CNAME=${CNAME:-saber-qwen4-serve}
SABER=/work/.cache/target-container/release/saber
BINMOUNT=()
if [ -n "${SABER_BIN:-}" ]; then
  [ -x "$SABER_BIN" ] || { echo "SABER_BIN=$SABER_BIN is not an executable" >&2; exit 1; }
  BINMOUNT=(-v "$SABER_BIN":/bin-saber:ro); SABER=/bin-saber
fi
OUT=$SHARED/serve-qwen4
ulimit -c 0
mkdir -p "$OUT"

if [ "${1:-}" = stop ]; then
  $CTR rm -f "$CNAME" >/dev/null 2>&1 && echo "stopped $CNAME" || echo "$CNAME was not running"
  exit 0
fi
BUILD=1; [ -n "${SABER_BIN:-}" ] && BUILD=0
while :; do
  case "${1:-}" in
    --no-build) BUILD=0; shift ;;
    --tp) TP=${2:-}; shift 2 ;;
    --tp=*) TP=${1#*=}; shift ;;
    *) break ;;
  esac
done
if [ "$TP" = 1 ]; then
  [ -z "$FN_EXPERTS_SET" ] && FN_EXPERTS=ep
  [ -z "$FN_ELASTIC_KV_MAX_SET" ] && FN_ELASTIC_KV_MAX=0
fi
ARGS=("$@")
if [ "${FN_AGENT_DEFAULTS:-1}" = 1 ]; then
  for d in "--fn-kv-lazy 1024" "--fn-prefill-yield 1" "--fn-ring-idle" "--spec-couple on"; do
    set -- $d
    case " ${ARGS[*]:-} " in *" --fn-kv-ram-gib "*) case "$1" in --fn-kv-lazy) continue ;; esac ;; esac
    case " ${ARGS[*]:-} " in *" $1 "*|*" $1="*) ;; *) ARGS+=("$@") ;; esac
  done
fi
# QW4-WP6d: thinking on by default (FN_THINKING=off, or a passed --fn-thinking, overrides it ONCE: the
# engine refuses the flag twice)
case " ${ARGS[*]:-} " in *" --fn-thinking "*|*" --fn-thinking="*) ;; *) ARGS+=(--fn-thinking "${FN_THINKING:-on}") ;; esac
case " ${ARGS[*]:-} " in *" --fn-max-ctx "*|*" --fn-max-ctx="*) ;; *) ARGS+=(--fn-max-ctx "$MAX_CTX") ;; esac
case " ${ARGS[*]:-} " in *" --fn-kv-dir "*) ;; *) [ "$NVME" != /mnt/nvme ] && ARGS+=(--fn-kv-dir "$NVME/saber-kv") ;; esac
is_fitq_src() {
  local p="$1"
  [ -f "$p" ] && [[ "$p" == *.fitq ]] && return 0
  [ -d "$p" ] && [ ! -f "$p/manifest.json" ] && compgen -G "$p/*.fitq" >/dev/null && return 0
  return 1
}
is_exl3_src() {
  local p="$1"
  [ -d "$p" ] && [ ! -f "$p/manifest.json" ] && [ -f "$p/config.json" ] && grep -q '"quant_method"[[:space:]]*:[[:space:]]*"exl3"' "$p/config.json" 2>/dev/null && return 0
  return 1
}
if is_fitq_src "$PACK" || is_exl3_src "$PACK"; then
  [ -z "$FN_TRUNK_SET" ] && FN_TRUNK=w8i-hc8-head
  [ -z "$FN_KV_SET" ] && [ ! -f "$PACK/kv_scales.json" ] && FN_KV=int8
  case " ${ARGS[*]:-} " in *" --fn-ple-resident "*) ;; *) ARGS+=(--fn-ple-resident) ;; esac
fi
if is_exl3_src "$PACK"; then
  case " ${ARGS[*]:-} " in *" --fn-hc-backend "*|*" --fn-hc-backend="*) ;; *) ARGS+=(--fn-hc-backend bf16) ;; esac
fi
# Pure D-Flash 2 default when the drafter pack (or native .fitq drafter) is present (FN_SPEC=mtp|off or explicit FN_MTP rolls back).
if [ "$FN_SPEC" = off ]; then
  FN_MTP=0
elif [ "$FN_SPEC" = auto ] && [ -z "$FN_MTP_SET" ]; then
  case " ${ARGS[*]:-} " in
    *" --fn-spec "*|*" --fn-spec="*|*" --fn-mtp "*|*" --fn-mtp="*) ;;
    *)
      if [ -f "$FN_DRAFT_PACK/manifest.json" ] || is_fitq_src "$FN_DRAFT_PACK"; then
        FN_SPEC=dflash2
      else
        FN_SPEC=mtp
      fi
      ;;
  esac
fi
if [ "$FN_SPEC" = dflash2 ]; then
  FN_MTP=0
  case " ${ARGS[*]:-} " in *" --fn-spec "*|*" --fn-spec="*) ;; *) ARGS+=(--fn-spec dflash2) ;; esac
  case " ${ARGS[*]:-} " in *" --fn-draft-pack "*|*" --fn-draft-pack="*) ;; *) ARGS+=(--fn-draft-pack "$FN_DRAFT_PACK") ;; esac
fi
ENGINE_CMD="$SABER engine --pack $PACK --fn-trunk $FN_TRUNK --fn-kv-dtype $FN_KV --fn-vram-elastic-kv-max-gib $FN_ELASTIC_KV_MAX \
  --fn-experts $FN_EXPERTS --fn-mtp $FN_MTP --fn-mtp-experts $FN_MTP_EXPERTS --tp $TP \
  --hip-lib /opt/rocm/lib/libamdhip64.so.7 --prebuilt /work/prebuilt/gfx1201 --fn-out $OUT/run \
  --fn-serve $PORT ${ARGS[*]}"
if [ "${SABER_PRINT_CMD:-0}" = 1 ]; then printf '%s\n' $ENGINE_CMD; exit 0; fi

if [ -z "${SABER_GPU_LOCK_HELD:-}" ] && $CTR ps --format '{{.Names}}' | grep -qE '^saber-(fn|qw)'; then
  echo "a saber-fn* / saber-qw* hold container is running (an agent holds the cards); stop it or wait" >&2
  $CTR ps --format '  {{.Names}} {{.Status}}' | grep -E 'saber-(fn|qw)' >&2; exit 1
fi
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE ":$PORT\$"; then echo "port $PORT is already in use" >&2; exit 1; fi
if [ "$BUILD" = 1 ]; then
  mkdir -p "$REPO/.cache/target-container" "$REPO/.cache/cargo-registry"
  echo "== $(date '+%F %T') building the release binary in the dev image ($(git -C "$REPO" rev-parse --short HEAD))"
  $CTR run --rm "${CTR_USER[@]}" --security-opt label=disable -v "$REPO":/work \
    -v "$REPO/.cache/cargo-registry":/opt/rust/cargo/registry -e CARGO_TARGET_DIR=/work/.cache/target-container \
    -w /work --entrypoint bash "$IMG" -c "cargo build --release -p saber-cli 2>&1 | tail -3" | tee "$OUT/build.log"
fi
[ -n "${SABER_BIN:-}" ] || [ -x "$REPO/.cache/target-container/release/saber" ] || { echo "no release binary at .cache/target-container/release/saber" >&2; exit 1; }

died() {
  local rc
  rc=$($CTR inspect -f '{{.State.ExitCode}}' "$CNAME" 2>/dev/null)
  [[ "$rc" =~ ^[0-9]+$ ]] || rc=1
  echo "the server exited $1 with code $rc$([ "$rc" = 86 ] && echo ' (a rank failed: FN73)'):" >&2
  $CTR logs "$CNAME" 2>&1 | tail -30 >&2
  [ "$rc" -ne 0 ] && exit "$rc"
  exit 1
}
# P2P is an optimisation only (a kernel with amdgpu.p2pmem_mb): without the helper, or without a pool, the
# array stays empty and the engine's boot fill takes the host route.
P2P=()
if [ -r "$REPO/tools/capture/p2p_mounts.sh" ]; then
  # shellcheck source=/dev/null
  . "$REPO/tools/capture/p2p_mounts.sh"
  p2p_mounts P2P
fi
mkdir -p "$NVME/saber-kv" || { echo "cannot create $NVME/saber-kv" >&2; exit 1; }
[ -f "$PACK/manifest.json" ] || is_fitq_src "$PACK" || is_exl3_src "$PACK" || { echo "no pack, .fitq, or EXL3 dir at $PACK (download with: tools/fetch_packs.sh qwen4; SABER_NVME=$NVME)" >&2; exit 1; }
EXTRA_MOUNTS=()
for _p in "$PACK" "$FN_DRAFT_PACK"; do
  [ -e "$_p" ] || continue
  _dir=$([ -f "$_p" ] && dirname "$_p" || echo "$_p")
  case "$_dir" in
    "$NVME/models"*|"$NVME/saber-packs"*|"$SHARED"*) ;;
    *) EXTRA_MOUNTS+=(-v "$_dir":"$_dir":ro) ;;
  esac
done
HIP_DEVS=${HIP_VISIBLE_DEVICES:-$([ "$TP" = 1 ] && echo "${GPU:-0}" || echo "0,1")}
$CTR rm -f "$CNAME" >/dev/null 2>&1 || true
$CTR run -d --name "$CNAME" --security-opt label=disable --security-opt seccomp=unconfined \
  "${CTR_GPU[@]}" "${CTR_USER[@]}" --ipc=host --network=host \
  -e SABER_QW4_BF16_DU="${SABER_QW4_BF16_DU:-1}" \
  -e SABER_QW4_TREE_FRONT="${SABER_QW4_TREE_FRONT:-1}" \
  -e SABER_TREE_SHMEM="${SABER_TREE_SHMEM:-0}" \
  -e SABER_TREE_SETTLE="${SABER_TREE_SETTLE:-0}" \
  -e SABER_QW4_FRONT10="${SABER_QW4_FRONT10:-1}" \
  -e SABER_QW4_BF16_TILE="${SABER_QW4_BF16_TILE:-0}" \
  -e SABER_P2P_MODE="${SABER_P2P_MODE:-sdma}" \
  ${SABER_GRAPH_SYMBOLS:+-e SABER_GRAPH_SYMBOLS="$SABER_GRAPH_SYMBOLS"} ${SABER_TQD_R512_FUSED:+-e SABER_TQD_R512_FUSED="$SABER_TQD_R512_FUSED"} -e HIP_VISIBLE_DEVICES="$HIP_DEVS" -e GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-3}" -e LD_LIBRARY_PATH=/opt/rocm/lib -e PYTHONDONTWRITEBYTECODE=1 -e SABER_NVME="$NVME" -e SABER_ONE_PROC="${SABER_ONE_PROC:-1}" ${SABER_DF2_REP_BODY:+-e SABER_DF2_REP_BODY="$SABER_DF2_REP_BODY"} ${SABER_PF_HC_SP:+-e SABER_PF_HC_SP="$SABER_PF_HC_SP"} ${SABER_PF_SP_SLICES:+-e SABER_PF_SP_SLICES="$SABER_PF_SP_SLICES"} "${P2P[@]}" \
  -v "$SHARED":"$SHARED" -v "$NVME"/models:"$NVME"/models:ro -v "$NVME"/saber-packs:"$NVME"/saber-packs:ro \
  -v "$NVME"/saber-kv:"$NVME"/saber-kv -v "$REPO":/work:ro ${EXTRA_MOUNTS[@]+"${EXTRA_MOUNTS[@]}"} ${BINMOUNT[@]+"${BINMOUNT[@]}"} -w /work --entrypoint /bin/bash "$IMG" \
  -c "ulimit -c 0; exec ${SERVE_PREFIX:-} $ENGINE_CMD" >/dev/null || { echo "$CTR run failed" >&2; exit 1; }
echo "== $(date '+%T') booting $CNAME on :$PORT (the pack loads from NVMe; usually 1-3 min)"
for i in $(seq 1 900); do
  curl -s --max-time 2 "localhost:$PORT/v1/models" >/dev/null 2>&1 && break
  if [ "$($CTR inspect -f '{{.State.Running}}' "$CNAME" 2>/dev/null)" != true ]; then
    died "before it listened"
  fi
  sleep 1
done
curl -s --max-time 2 "localhost:$PORT/v1/models" >/dev/null 2>&1 || { echo "never listened in 900 s" >&2; exit 1; }
echo "== $(date '+%T') serving after ${i} s: http://$(hostname -I 2>/dev/null | awk '{print $1}'):$PORT/v1  (model id: see /v1/models)"
curl -s "localhost:$PORT/v1/models" | head -c 400; echo
echo "== a later exit: \`$CTR wait $CNAME\` prints the server's exit code (86 = a rank failed; the log's last line names it)"
