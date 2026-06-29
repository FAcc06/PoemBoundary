#!/usr/bin/env bash
# 4-GPU LoRA SFT on is-lyra — reads 5class data + prompt directly (no SFT build step).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export HF_HOME="${HF_HOME:-/scratch/youpeng2/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TMPDIR="${TMPDIR:-/scratch/youpeng2/tmp}"
mkdir -p "$HF_HOME" "$TMPDIR"

source "${VENV_PATH:-$ROOT/.venv}/bin/activate"

VARIANT="${VARIANT:-v1_token}"
CONTEXT_WINDOW="${CONTEXT_WINDOW:-1}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
# Wider context → longer user blocks; override if OOM: MAX_SEQ_LENGTH=4096
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-2048}"
RUN_NAME="${RUN_NAME:-qwen3_8b_${VARIANT}_ctx${CONTEXT_WINDOW}}"
OUTPUT_DIR="outputs/${RUN_NAME}"
BASELINE_DIR="outputs/baseline_${VARIANT}_ctx${CONTEXT_WINDOW}/test"
SKIP_IF_DONE="${SKIP_IF_DONE:-0}"

if [[ "$SKIP_IF_DONE" == "1" ]]; then
  if [[ -f "$BASELINE_DIR/eval_results.json" ]]; then
    echo "SKIP baseline (exists): $BASELINE_DIR"
    SKIP_BASELINE=1
  fi
  if [[ -f "$OUTPUT_DIR/eval_sft/eval_results.json" && -d "$OUTPUT_DIR/adapter_model" ]]; then
    echo "SKIP train+SFT eval (exists): $OUTPUT_DIR/eval_sft"
    if [[ "${SKIP_BASELINE:-0}" == "1" ]]; then
      exit 0
    fi
    # baseline missing but SFT done — still run baseline if needed
    BASELINE_ONLY=1
  fi
fi

if [[ "${SKIP_BASELINE:-0}" != "1" ]]; then
  echo "== Baseline (no SFT) on test, variant=$VARIANT =="
  python scripts/evaluate_sft.py \
    --model_name_or_path "$MODEL" \
    --variant "$VARIANT" \
    --context_window "$CONTEXT_WINDOW" \
    --split test \
    --output_dir "$BASELINE_DIR" \
    --bf16
fi

if [[ "${BASELINE_ONLY:-0}" == "1" ]]; then
  echo "BASELINE_ONLY=1 — skip training."
  exit 0
fi

echo "== Train (4 GPUs), variant=$VARIANT context=$CONTEXT_WINDOW max_seq=$MAX_SEQ_LENGTH =="
MASTER_PORT="${MASTER_PORT:-$((29500 + RANDOM % 1000))}"
echo "Using MASTER_PORT=$MASTER_PORT"
torchrun --nproc_per_node=4 --master_port="$MASTER_PORT" scripts/train_sft.py \
  --model_name_or_path "$MODEL" \
  --variant "$VARIANT" \
  --context_window "$CONTEXT_WINDOW" \
  --output_dir "$OUTPUT_DIR" \
  --num_train_epochs 3 \
  --learning_rate 2e-5 \
  --max_seq_length "$MAX_SEQ_LENGTH" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --bf16

echo "== Evaluate SFT on test (baseline already at $BASELINE_DIR) =="
python scripts/evaluate_sft.py \
  --model_name_or_path "$MODEL" \
  --adapter_path "$OUTPUT_DIR/adapter_model" \
  --variant "$VARIANT" \
  --context_window "$CONTEXT_WINDOW" \
  --split test \
  --output_dir "$OUTPUT_DIR/eval_sft" \
  --bf16

echo "Done."
echo "  Baseline: $BASELINE_DIR"
echo "  SFT:      $OUTPUT_DIR/eval_sft"
