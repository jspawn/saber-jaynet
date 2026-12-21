#!/usr/bin/env bash
# Unified Saber Engine launcher for ALL native FitQ (.fitq) models and legacy packs.
# Auto-detects model family (Qwen 4 MoE / Flash-Next, Dense 27B qwen3_5, Inkling 2) and dispatches
# with optimal zero-repack FitQ + D-Flash 2 defaults.
#
# Examples:
#   tools/serve.sh --model /mnt/nvme/models/fitq-qwen4/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake
#   tools/serve.sh --model /path/to/Qwen4.fitq --drafter /path/to/Qwen4-DFlash2.fitq --vision lazy
#   tools/serve.sh --model /path/to/Qwen3.8-27B-FITQ-4.00bpw --tp 2 --port 8080
#   tools/serve.sh --model /path/to/Inkling-2-Mini-FITQ --drafter /path/to/Inkling-DFlash2-FITQ --tp 2
#   tools/serve.sh list              # list discovered .fitq models under $SABER_NVME/models
#   tools/serve.sh stop              # stop any running Saber serve container
#
# Extra arguments after `--` (or unknown flags) are forwarded straight to the underlying launcher.
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
. "$REPO/tools/lib/container.sh"
NVME=${SABER_NVME:-/mnt/nvme}

usage() {
  cat <<'EOF'
Usage:
  tools/serve.sh --model <path-to-.fitq-or-dir> [options] [-- <engine-args>...]
  tools/serve.sh list
  tools/serve.sh stop

Options:
  --model PATH       Path to a .fitq file/dir, an EXL3 v2 directory, or a legacy Saber pack
  --drafter PATH     Optional D-Flash 2 drafter (.fitq file, directory, or legacy pack; "off" disables)
  --tp 1|2           Tensor parallel width (default: 2; Qwen4 FITQ/EXL3 v2, 27B, and Inkling 2 support 1 or 2)
  --port PORT        HTTP listen port (default: 8080)
  --vision MODE      Vision tower mode: on | lazy | off (auto when omitted)
  --no-build         Skip container release build and reuse existing binary
  -h, --help         Show this help
EOF
}

is_fitq_src() {
  local p="$1"
  [ -f "$p" ] && [[ "$p" == *.fitq ]] && return 0
  [ -d "$p" ] && [ ! -f "$p/manifest.json" ] && compgen -G "$p/*.fitq" >/dev/null && return 0
  return 1
}

detect_family() {
  local p="$1"
  python3 - "$p" <<'PY'
import glob, json, os, struct, sys

p = sys.argv[1]
root = os.path.dirname(p) if os.path.isfile(p) else p

# 1. Legacy Saber pack manifest
mp = os.path.join(root, "manifest.json")
if os.path.isfile(mp):
    m = json.load(open(mp))
    mod = m.get("model", "")
    if mod == "qwen4_exp":
        print("flashnext"); sys.exit(0)
    if mod == "qwen4_moe":
        print("qwen4"); sys.exit(0)
    if mod == "inkling2_loop":
        print("inkling2"); sys.exit(0)
    print("27b"); sys.exit(0)

# 2. HuggingFace / FitQ config.json
cp = os.path.join(root, "config.json")
if os.path.isfile(cp):
    c = json.load(open(cp))
    mt = c.get("model_type") or c.get("text_config", {}).get("model_type", "")
    tc_mt = c.get("text_config", {}).get("model_type", "")
    if mt == "qwen4_exp" or tc_mt == "qwen4_exp":
        print("flashnext"); sys.exit(0)
    if mt == "qwen4_moe" or tc_mt == "qwen4_moe":
        print("qwen4"); sys.exit(0)
    if mt == "inkling2_loop" or tc_mt == "inkling2_loop":
        print("inkling2"); sys.exit(0)
    if "num_experts" in c.get("text_config", {}) or "num_experts" in c:
        tc = c.get("text_config", c)
        print("flashnext" if tc.get("hidden_size") == 2560 else "qwen4"); sys.exit(0)
    print("27b"); sys.exit(0)

# 3. Bare .fitq header inspection (works even without config.json)
fp = p if os.path.isfile(p) else (sorted(glob.glob(os.path.join(p, "*.fitq"))) or [""])[0]
if fp and os.path.isfile(fp):
    with open(fp, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(16)[8:])[0]
        hdr = json.loads(fh.read(hdr_len))
    keys = hdr.get("tensors", {})
    if any("mlp.experts.0." in k for k in keys):
        if any("language_model.model.embed_norm" in k or "final_input.query" in k for k in keys):
            print("inkling2"); sys.exit(0)
        emb = keys.get("model.language_model.embed_tokens.weight") or keys.get("model.embed_tokens.weight") or {}
        if emb.get("shape", [0, 0])[-1] == 2560:
            print("flashnext"); sys.exit(0)
        print("qwen4"); sys.exit(0)
    if any("linear_attn.in_proj_qkv" in k for k in keys):
        print("27b"); sys.exit(0)

print("unknown")
PY
}

list_fitq() {
  python3 - "$NVME/models" <<'PY'
import glob, json, os, struct, sys

root = sys.argv[1]
if not os.path.isdir(root):
    print(f"No models directory at {root}")
    sys.exit(0)

found = sorted(glob.glob(os.path.join(root, "**", "*.fitq"), recursive=True))
if not found:
    print(f"No .fitq files found under {root}")
    sys.exit(0)

print(f"{'ROLE':10s} {'FAMILY':9s} {'VISION':6s} {'SIZE':8s} PATH")
for fp in found:
    sz = os.path.getsize(fp) / (1024 ** 3)
    d = os.path.dirname(fp)
    role = "target"
    fam = "unknown"
    vis = "no"
    try:
        with open(fp, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(16)[8:])[0]
            hdr = json.loads(fh.read(hdr_len))
        ks = hdr.get("tensors", {})
        if any(k.startswith("model.visual.") for k in ks):
            vis = "yes"
        if "fc.weight" in ks or "model.fc.weight" in ks:
            role = "drafter"
        if any("mlp.experts.0." in k for k in ks):
            if any("final_input.query" in k for k in ks):
                fam = "inkling2"
            else:
                emb = ks.get("model.language_model.embed_tokens.weight") or ks.get("model.embed_tokens.weight") or {}
                fam = "flashnext" if emb.get("shape", [0, 0])[-1] == 2560 else "qwen4"
        elif any("linear_attn.in_proj_qkv" in k for k in ks):
            fam = "27b"
        elif role == "drafter":
            cp = os.path.join(d, "config.json")
            if os.path.isfile(cp):
                c = json.load(open(cp))
                h = c.get("hidden_size", 0)
                fam = "flashnext" if h == 2560 else ("qwen4" if h == 2048 else ("inkling2" if h == 2304 else "27b"))
    except Exception:
        pass
    print(f"{role:10s} {fam:9s} {vis:6s} {sz:6.2f}GB {d}")
PY
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ] || [ $# -eq 0 ]; then
  usage; exit 0
fi

if [ "${1:-}" = list ]; then
  list_fitq; exit 0
fi

if [ "${1:-}" = stop ]; then
  stopped=0
  for n in saber-qwen4-serve saber-27b-serve saber-27b-tp1-serve saber-inkling-serve saber-flashnext-serve; do
    if $CTR container exists "$n" >/dev/null 2>&1 || $CTR inspect "$n" >/dev/null 2>&1; then
      $CTR rm -f "$n" >/dev/null 2>&1 && echo "stopped $n" && stopped=1
    fi
  done
  [ "$stopped" = 1 ] || echo "no Saber serve container was running"
  exit 0
fi

MODEL=""
DRAFTER=""
TP=""
PORT_ARG=""
VISION=""
NO_BUILD=0
EXTRA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL=${2:-}; shift 2 ;;
    --model=*) MODEL=${1#*=}; shift ;;
    --drafter) DRAFTER=${2:-}; shift 2 ;;
    --drafter=*) DRAFTER=${1#*=}; shift ;;
    --tp) TP=${2:-}; shift 2 ;;
    --tp=*) TP=${1#*=}; shift ;;
    --port) PORT_ARG=${2:-}; shift 2 ;;
    --port=*) PORT_ARG=${1#*=}; shift ;;
    --vision) VISION=${2:-}; shift 2 ;;
    --vision=*) VISION=${1#*=}; shift ;;
    --no-build) NO_BUILD=1; shift ;;
    --) shift; EXTRA+=("$@"); break ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

[ -n "$MODEL" ] || { echo "error: --model <path-to-.fitq-or-dir> is required" >&2; usage >&2; exit 2; }
[ -e "$MODEL" ] || { echo "error: model path does not exist: $MODEL" >&2; exit 1; }
MODEL=$(readlink -f "$MODEL")
if [ -n "$DRAFTER" ] && [ "$DRAFTER" != off ] && [ "$DRAFTER" != none ]; then
  [ -e "$DRAFTER" ] || { echo "error: drafter path does not exist: $DRAFTER" >&2; exit 1; }
  DRAFTER=$(readlink -f "$DRAFTER")
fi

FAMILY=$(detect_family "$MODEL")
echo "== saber serve: detected family=$FAMILY model=$MODEL"

NB=()
[ "$NO_BUILD" = 1 ] && NB=(--no-build)
[ -n "$PORT_ARG" ] && export PORT="$PORT_ARG"

case "$FAMILY" in
  flashnext)
    export PACK="$MODEL"
    if [ "$DRAFTER" = off ] || [ "$DRAFTER" = none ]; then
      export FN_SPEC=off
    elif [ -n "$DRAFTER" ]; then
      export FN_SPEC=dflash2
      export FN_DRAFT_PACK="$DRAFTER"
    elif is_fitq_src "$MODEL"; then
      parent=$(dirname "$( [ -f "$MODEL" ] && dirname "$MODEL" || echo "$MODEL" )")
      cand=""
      for pat in "*Flash-Next*DFlash2*FITQ*" "*DFlash2*FITQ*8.00*" "*DFlash2*FITQ*6.00*" "*DFlash2*FITQ*"; do
        for d in "$parent"/$pat; do
          if is_fitq_src "$d"; then cand="$d"; break 2; fi
        done
      done
      if [ -n "$cand" ]; then
        echo "== saber serve: auto-selected sibling FitQ D-Flash 2 drafter: $cand"
        export FN_SPEC=dflash2
        export FN_DRAFT_PACK="$cand"
      fi
    fi
    [ -n "$VISION" ] && EXTRA+=(--fn-vision "$VISION")
    exec "$REPO/tools/serve_flashnext.sh" "${NB[@]}" "${EXTRA[@]}"
    ;;
  qwen4)
    export PACK="$MODEL"
    if [ "$DRAFTER" = off ] || [ "$DRAFTER" = none ]; then
      export FN_SPEC=off
    elif [ -n "$DRAFTER" ]; then
      export FN_SPEC=dflash2
      export FN_DRAFT_PACK="$DRAFTER"
    elif is_fitq_src "$MODEL"; then
      # Auto-discover a sibling *DFlash2*FITQ* drafter (prefer 8.00bpw zero-requant plain8).
      parent=$(dirname "$( [ -f "$MODEL" ] && dirname "$MODEL" || echo "$MODEL" )")
      cand=""
      for pat in "*DFlash2*FITQ*8.00*" "*DFlash2*FITQ*6.00*" "*DFlash2*FITQ*"; do
        for d in "$parent"/$pat; do
          if is_fitq_src "$d"; then cand="$d"; break 2; fi
        done
      done
      if [ -n "$cand" ]; then
        echo "== saber serve: auto-selected sibling FitQ D-Flash 2 drafter: $cand"
        export FN_SPEC=dflash2
        export FN_DRAFT_PACK="$cand"
      fi
    fi
    [ -n "$TP" ] && export TP="$TP"
    [ -n "$VISION" ] && EXTRA+=(--fn-vision "$VISION")
    exec "$REPO/tools/serve_qwen4.sh" "${NB[@]}" "${EXTRA[@]}"
    ;;
  27b)
    export PACK="$MODEL"
    if [ "$DRAFTER" = off ] || [ "$DRAFTER" = none ]; then
      export DRAFT_PACK=none
    elif [ -n "$DRAFTER" ]; then
      export DRAFT_PACK="$DRAFTER"
    fi
    [ -n "$TP" ] && NB=(--tp "$TP" "${NB[@]}")
    [ -n "$VISION" ] && EXTRA+=(--vision "$VISION")
    exec "$REPO/tools/serve_27b.sh" "${NB[@]}" "${EXTRA[@]}"
    ;;
  inkling2)
    export INK_PACK="$MODEL"
    [ -n "$TP" ] && export INK_TP="$TP"
    if [ -n "$DRAFTER" ] && [ "$DRAFTER" != off ] && [ "$DRAFTER" != none ]; then
      EXTRA+=(--ink-drafter dflash2 --ink-dflash2-path "$DRAFTER")
    fi
    exec "$REPO/tools/serve_inkling.sh" "${NB[@]}" "${EXTRA[@]}"
    ;;
  *)
    echo "error: could not detect Saber model family for $MODEL (expected Qwen4 MoE, Dense 27B, or Inkling 2)" >&2
    exit 1
    ;;
esac
