#!/usr/bin/env bash
# Full remaining grid: ctx {0,2,3} × variants {V1,V2,V3}. Skips ctx=1 (already completed).
#
# Each job: baseline + LoRA train + SFT eval (4 GPUs via launch_4gpu.sh).
# Python train/eval code unchanged — only --context_window differs.
#
# Usage (PoemBoundarySFT repo root):
#   bash scripts/launch_context_023.sh
#
# Optional:
#   VARIANT=v2_combined bash scripts/launch_context_023.sh   # one feature only
#   SKIP_IF_DONE=0 bash scripts/launch_context_023.sh      # force re-run
#   NGPUS=4 NPROC=4 bash scripts/launch_context_023.sh       # default torchrun GPUs
#
# After all jobs (+ existing ctx=1 results):
#   python scripts/summarize_six_per_label.py --context-windows 0,1,2,3
#   CONTEXT_WINDOWS="0 1 2 3" bash scripts/analyze_all_per_label.sh
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export HF_HOME="${HF_HOME:-/scratch/youpeng2/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TMPDIR="${TMPDIR:-/scratch/youpeng2/tmp}"
mkdir -p "$HF_HOME" "$TMPDIR"

# Defaults: all features, contexts 0/2/3 only, skip finished outputs
export VARIANT="${VARIANT:-all}"
export CONTEXT_WINDOWS="${CONTEXT_WINDOWS:-0 2 3}"
export SKIP_IF_DONE="${SKIP_IF_DONE:-1}"

echo "=== Context ablation (skip ctx=1) ==="
echo "  VARIANT=$VARIANT"
echo "  CONTEXT_WINDOWS=$CONTEXT_WINDOWS"
echo "  SKIP_IF_DONE=$SKIP_IF_DONE"
echo "  Jobs: 3 variants × ${CONTEXT_WINDOWS// /,} = see loop below"
echo ""

exec bash "$ROOT/scripts/launch_context_sweep.sh"
