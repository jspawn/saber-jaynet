#!/usr/bin/env bash
# Standalone numerical test. The host emits synthetic records only.
set -euo pipefail
cd "$(dirname "$0")/../.."
rocm=${ROCM_PATH:-/opt/rocm}
tmp=$(mktemp -d)
trap 'rm -f "$tmp/check" "$tmp/vectors"; rmdir "$tmp"' EXIT
cargo run --release -p saber-mem --example dense_fitq_vectors > "$tmp/vectors"
"$rocm/bin/hipcc" -O3 --offload-arch=gfx1201 -Icrates/saber-kernels/hip tools/dense_fitq/check.hip -o "$tmp/check"
pids=$("$rocm/bin/rocm-smi" --showpids)
printf '%s\n' "$pids"
grep -q 'No KFD PIDs' <<<"$pids" || { echo "GPUs busy" >&2; exit 1; }
"$tmp/check" < "$tmp/vectors"
