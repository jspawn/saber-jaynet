#!/usr/bin/env bash
# Boot Saber's served Inkling 2 Mini (the engine's defaults) on two cards (TP=2) or ONE card (TP=1): the
# layout follows the GPU count (two or more AMD GPUs -> TP=2, one -> TP=1); the one download serves both
# (the pack's tp1/ folder is the one-card view of the same files).
#
#   tools/serve_inkling.sh             # build the release binary in the dev image, then serve on :8080
#   tools/serve_inkling.sh --no-build  # reuse the last container build
#   tools/serve_inkling.sh stop        # stop the server container
#   PORT=8100 tools/serve_inkling.sh   # another port
#   SABER_NVME=/data/saber tools/serve_inkling.sh   # the storage root tools/fetch_packs.sh inkling used
#   INK_PACK=/data/packs/my-inkling-pack tools/serve_inkling.sh --no-build   # another pack directory
#   INK_TP=1 tools/serve_inkling.sh    # force one card (DEVICE=<HIP index>, default 0); INK_TP=2 forces two
#
# Extra arguments go to `saber engine` (e.g. --ink-serve-ctx 16384). The pack is the published one
# (Hugging Face Launch80/Inkling-2-Mini-NVFP4-SABER, `tools/fetch_packs.sh inkling`): self-contained, its
# dense records and model files in its own base/ (HF3; `inkpaths:` boot line). A pack without base/ reads
# the checkpoint at the path its manifest records, which must then be mounted (it is, under $SABER_NVME/models).
# INK51: the default drafter is DFlash2 (iu8 layers, depth 7, gate prod:0.4:2) when its pack sits beside the
# model pack ($(dirname $INK_PACK)/inkling-2-mini-dflash2, fetched by `tools/fetch_packs.sh inkling`) or at
# <pack>/dflash2; without it the bundled DSpark drafter serves (boot line `INK51 drafter:`). Rollback: pass
# `--ink-drafter dspark`; another drafter pack: `--ink-dflash2-path DIR` (mount it yourself).
# INK52 / INK57: split-key decode attention + the row-shared verify body (`--ink-p49 ks,rv4`) is the default
# (long-context decode / verify; byte-equal at <= 2,048 keys; rv4 byte-equal to ks per row). Rollbacks: pass
# `--ink-p49 ks` (INK52's per-row verify) or `--ink-p49 none` (no split).
# INK59: the byte-equal prefill trunk re-tiles (`--ink-p58 all`, INK58) are the default. Rollback: pass
# `--ink-p58 none` (the shipped trunk bodies).
# INK61: the bf16 coded prefill reduce wire (`--ink-p55 c16`, INK55 / INK60's KL) is the default. Rollback:
# pass `--ink-p55 none` (the pulled f32 exchange).
# INK61: the byte-equal prefill stack (`--ink-p61 ab`: the MXFP8 64-row tile + the router with the act quant)
# is the default. Rollback: pass `--ink-p61 none` (the shipped bodies).
# INK62: the NVFP4 MoE prefill GEMM on the 64 x 256 tile with the prefetched slab (`--ink-p62 w`, byte-equal)
# is the default. Rollback: pass `--ink-p62 none` (FN153's 64 x 128 tile).
# INKP30R: INK30's latency twins (`--ink-fuse all17,cl8,r1,p30`: DPP / permlanex16 forms of ink_xsd, ink_xsdc,
# ink_combine_push, ink_msg_z3, ink_msg_out3n; byte-equal) are the default. Rollback: pass `--ink-fuse all17,cl8,r1`.
# INKL1: the NVFP4 MoE back half in two launches at the decode tile (`--ink-fuse all17,cl8,r1,p30,l1`: ink_l1's
# gate_up + SwiGLU + quant, down + combine + push; byte-equal) is the default. Rollback: pass `--ink-fuse all17,cl8,r1,p30`.
# FN-MQFLAT: that back half on GLOBAL weight addressing (`--ink-fuse all17,cl8,r1,p30,l1,mq`: ink_l1mq, A staged first
# branchless, LDS-only slab barriers; byte-equal) is the default. Rollback: pass `--ink-fuse all17,cl8,r1,p30,l1`.
# INK-S2: + `l2,gv,g2` (`--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2`: the decode visit's MoE scratch outside the zeroed
# region + the 8-bit trunk GEMVs on ink_gv / ink_g2; byte-equal) is the default. Rollback: pass `--ink-fuse all17,cl8,r1,p30,l1,mq`.
# INK-MSG2: + `mg` (`--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg`: the prefill message gate in one launch above
# 127 rows, ink_mg_t16_n768; byte-equal) is the default. Rollback: pass `--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2`.
# DMA-WIRE2: + `dw` (`--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg,dw`: the TP2 prefill reduces of >= 256 rows on the
# pulled SDMA wire, saber_hip::DmaWire + ink_dw; byte-equal) is the default. Rollback: pass `--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg`.
# INK-WVFLIP: + `wv` (`--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg,dw,wv`: INK-WAVE2's served wavefront, two grid
# prefill chunks of the lone admitted sequence a pair on the dw wire; byte-equal, prefill +4.2..+5.4 %, single decode
# -1.30 % accepted by the user; +2.07 GiB a card) is the default. Rollback: pass `--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg,dw`.
# INK-FRFLIP: + `fr` (`--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg,dw,wv,fr`: INK-FAR's prefill attention restage,
# the wm128 launches on ink_far_db128; byte-equal, prefill +3.3 / +4.9 % at 16k / 32K, 0 VRAM) is the default.
# Rollback: pass `--ink-fuse all17,cl8,r1,p30,l1,mq,l2,gv,g2,mg,dw,wv`.
# INK-NSLOTFLIP: INK-NSLOT's uneven-depth verify (`--ink-mtp-batch 2:7,4:7,8:7 --ink-mtp-het 24`: batched rounds
# draft 7 a stream in the one DFlash2 pass and spread 24 verify rows by the running top-1 product; byte-equal,
# BetterBench conc-8 +7.9 %, single tied, 0 % KV) is the default; under DSpark it stands down by name (the table back
# to 2:2,4:2,8:2). Boot line `INKNSLOT boot` (echoed below). Rollback: pass `--ink-mtp-batch 2:2,4:2,8:2 --ink-mtp-het 0`.
# INK-ROTF: the prefill trunk's per-row activation scales on block-Hadamard-256-rotated rows (`--ink-num i8r,r256`)
# are the default. They read a rotated overlay (`inkrot-overlay/1`, ~272 MiB a rank) at <pack>/inkrot-h256 (or
# `--ink-rot-dir DIR`, mounted yourself), built once from the pack's own records:
#   python3 tools/pack/build_inkrot_overlay.py --checkpoint <the pack's checkpoint> --base <pack> \
#       --out $SABER_NVME/saber-packs/<name>-inkrot-h256 --rot h256 --forms b && ln -s <that dir> <pack>/inkrot-h256
# Without it (or when its records' sha256 do not bind to the served pack, or on one card) the server STANDS DOWN
# to `--ink-num none` and prints `INKROT FALLBACK` (echoed below). Rollback: pass `--ink-num none`.
# OpenAI-compatible: /v1/models, /v1/chat/completions, /v1/completions; served name Inkling-2-Mini.
# Logs: podman logs -f saber-inkling-serve. Refuses to start while another Saber server holds the cards.
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
. "$REPO/tools/lib/container.sh"
IMG=${SABER_IMAGE:-localhost/saber-dev:latest}
NVME=${SABER_NVME:-/mnt/nvme}
PACK=${INK_PACK:-$NVME/saber-packs/inkling-2-mini-nvfp4}
PORT=${PORT:-8080}
CNAME=${CNAME:-saber-inkling-serve}
OUT=${SABER_SHARED:-$HOME/saber-cache}/serve-inkling   # the serve plane's files (rendered template)

if [ "${1:-}" = stop ]; then
  $CTR stop -t 30 "$CNAME" >/dev/null 2>&1 && echo "stopped $CNAME" || echo "$CNAME was not running"
  $CTR rm -f "$CNAME" >/dev/null 2>&1 || true
  exit 0
fi
BUILD=1
[ "${1:-}" = --no-build ] && { BUILD=0; shift; }

if $CTR ps --format '{{.Names}}' | grep -qE '^saber-(flashnext-serve|27b)'; then
  echo "another Saber server holds the cards; stop it first:" >&2
  $CTR ps --format '  {{.Names}} {{.Status}}' | grep saber >&2; exit 1
fi
if $CTR ps --format '{{.Names}}' | grep -qE '^saber-(fn|ink|cons|hf)'; then
  echo "a saber hold container is running (an agent holds the cards); stop it or wait" >&2; exit 1
fi
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE ":$PORT\$"; then echo "port $PORT is already in use" >&2; exit 1; fi
is_fitq_src() {
  local p="$1"
  [ -f "$p" ] && [[ "$p" == *.fitq ]] && return 0
  [ -d "$p" ] && [ ! -f "$p/manifest.json" ] && compgen -G "$p/*.fitq" >/dev/null && return 0
  return 1
}
[ -f "$PACK/manifest.json" ] || is_fitq_src "$PACK" || { echo "no pack or .fitq at $PACK (tools/fetch_packs.sh inkling; SABER_NVME=$NVME)" >&2; exit 1; }
# the layout from the GPU count (KFD topology nodes with a GPU id), unless INK_TP says
TP=${INK_TP:-auto}
if [ "$TP" = auto ]; then
  ngpu=0
  for g in /sys/class/kfd/kfd/topology/nodes/*/gpu_id; do [ -r "$g" ] && [ "$(cat "$g")" != 0 ] && ngpu=$((ngpu + 1)); done
  if [ "$ngpu" -ge 2 ]; then TP=2; elif [ "$ngpu" = 1 ]; then TP=1; else echo "no AMD GPU found (/sys/class/kfd); set INK_TP=1|2" >&2; exit 1; fi
  echo "== $ngpu GPU(s) -> TP=$TP"
fi
case "$TP" in
  2) DEVS=${HIP_DEVICES:-0,1} ;;
  1) DEVS=${DEVICE:-0}
     [[ "$DEVS" =~ ^[0-9]+$ ]] || { echo "DEVICE=$DEVS: TP=1 serves on ONE HIP device index" >&2; exit 2; }
     # Native .fitq serves TP=1 directly from the same container; legacy packs use the tp1/ view.
     if ! is_fitq_src "$PACK" && ! grep -q '"layout": "tp1-view"' "$PACK/manifest.json"; then
       [ -f "$PACK/tp1/manifest.json" ] || { echo "$PACK has no tp1/ (the one-card view): re-run tools/fetch_packs.sh inkling" >&2; exit 1; }
       PACK=$PACK/tp1
     fi ;;
  *) echo "INK_TP=$TP: 1 (one card) | 2 (two cards) | auto" >&2; exit 2 ;;
esac

if [ "$BUILD" = 1 ]; then
  mkdir -p "$REPO/.cache/target-container" "$REPO/.cache/cargo-registry"
  echo "== $(date '+%F %T') building the release binary in the dev image ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null))"
  $CTR run --rm "${CTR_USER[@]}" --security-opt label=disable -v "$REPO":/work \
    -v "$REPO/.cache/cargo-registry":/opt/rust/cargo/registry -e CARGO_TARGET_DIR=/work/.cache/target-container \
    -w /work --entrypoint bash "$IMG" -c "cargo build --release -p saber-cli 2>&1 | tail -3"
fi
BIN=$REPO/.cache/target-container/release/saber
[ -x "$BIN" ] || { echo "no release binary at $BIN (run without --no-build)" >&2; exit 1; }

# the pack at its own path; the storage root's models/ and saber-packs/ (a pack without base/ reads the
# recorded checkpoint, a maintainer's pack links its trunk8/ overlay there), read-only
mkdir -p "$OUT" || { echo "cannot create $OUT" >&2; exit 1; }
PACK_MNT=$([ -f "$PACK" ] && dirname "$PACK" || echo "$PACK")
MNT=(-v "$PACK_MNT":"$PACK_MNT":ro -v "$OUT":/out)
# a one-card view reads its TP=2 pack's files (its manifest's `blobs`): mount that root too
[ "$TP" = 1 ] && [ "$(basename "$PACK")" = tp1 ] && MNT+=(-v "$(dirname "$PACK")":"$(dirname "$PACK")":ro)
for d in "$NVME/models" "$NVME/saber-packs"; do [ -d "$d" ] && MNT+=(-v "$d":"$d":ro); done
# Auto-mount any explicit --ink-dflash2-path outside $NVME/models
_prev=""
for _a in "$@"; do
  if [ "$_prev" = "--ink-dflash2-path" ] && [ -e "$_a" ]; then
    _dd=$([ -f "$_a" ] && dirname "$_a" || echo "$_a")
    MNT+=(-v "$_dd":"$_dd":ro)
  fi
  _prev="$_a"
done
# INK51: the DFlash2 drafter pack beside the TP=2 pack (the engine's auto-discovery path)
PROOT=$PACK; [ "$TP" = 1 ] && [ "$(basename "$PACK")" = tp1 ] && PROOT=$(dirname "$PACK")
DF2=$(dirname "$PROOT")/inkling-2-mini-dflash2
[ -f "$DF2/manifest.json" ] && MNT+=(-v "$DF2":"$DF2":ro)
$CTR rm -f "$CNAME" >/dev/null 2>&1 || true
$CTR run -d --name "$CNAME" --security-opt label=disable --security-opt seccomp=unconfined \
  "${CTR_GPU[@]}" "${CTR_USER[@]}" --ipc=host --network=host \
  -e SABER_ONE_PROC="${SABER_ONE_PROC:-1}" -e HIP_VISIBLE_DEVICES="$DEVS" -e LD_LIBRARY_PATH=/opt/rocm/lib "${MNT[@]}" \
  -v "$REPO":/work:ro -v "$BIN":/opt/saber/saber:ro -w /work --entrypoint /opt/saber/saber "$IMG" \
  engine --pack "$PACK" --tp "$TP" --prebuilt /work/prebuilt/gfx1201 --hip-lib /opt/rocm/lib/libamdhip64.so.7 \
  --ink-serve "$PORT" --ink-serve-seqs 8 --ink-out /out "$@" >/dev/null || { echo "$CTR run failed" >&2; exit 1; }
echo "== $(date '+%T') booting $CNAME on :$PORT (TP=$TP on HIP device(s) $DEVS; usually under a minute)"
for i in $(seq 1 600); do
  $CTR logs "$CNAME" 2>&1 | grep -q 'inkserve listening' && break
  if [ "$($CTR inspect -f '{{.State.Running}}' "$CNAME" 2>/dev/null)" != true ]; then
    echo "the server exited before it listened (code $($CTR inspect -f '{{.State.ExitCode}}' "$CNAME" 2>/dev/null)):" >&2
    $CTR logs "$CNAME" 2>&1 | tail -30 >&2; exit 1
  fi
  sleep 1
done
$CTR logs "$CNAME" 2>&1 | grep -q 'inkserve listening' || { echo "never listened in 600 s" >&2; exit 1; }
$CTR logs "$CNAME" 2>&1 | grep -E '^inkpaths' | head -1
# INK-ROTF: the rotated prefill trunk's state (bound overlay records, or the loud stand-down to `--ink-num none`)
$CTR logs "$CNAME" 2>&1 | grep -E '^INKROT (boot|FALLBACK)' | cut -c1-240
$CTR logs "$CNAME" 2>&1 | grep -E '^(INKNSLOT boot|INKNSLOT het)' | head -2 | cut -c1-240
if [ "$TP" = 2 ] && ! is_fitq_src "$PACK" && ! [ -f "$PACK/inkrot-h256/manifest.json" ]; then
  echo "== NOTE: no rotation overlay at $PACK/inkrot-h256: serving --ink-num none (see the INK-ROTF note at the top of $0)" >&2
fi
echo "== $(date '+%T') serving after ${i} s: http://$(hostname -I 2>/dev/null | awk '{print $1}'):$PORT/v1  (model Inkling-2-Mini)"
