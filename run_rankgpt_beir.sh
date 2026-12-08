#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

INPUT_BASE_DIR="${INPUT_BASE_DIR:?Set INPUT_BASE_DIR to the directory containing the BEIR input files}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/rankgpt}"
LLM_NAME="${LLM_NAME:-meta-llama/Meta-Llama-3.1-8B-Instruct}"
RANKGPT_VLLM_MAX_MODEL_LEN="${RANKGPT_VLLM_MAX_MODEL_LEN:-18000}"

# INPUT_BASE_DIR is required. Override OUTPUT_ROOT / LLM_NAME as needed.

TASKS=(
  "nq"
  "trec-covid"
  "nfcorpus"
  "fiqa"
  "scifact"
  "scidocs"
  "fever"
  "climate-fever"
  "dbpedia-entity"
  "robust04"
  "trec-news"
  "bioasq"
  "signal"
  "touche"
)

mkdir -p "$OUTPUT_ROOT"

for TASK in "${TASKS[@]}"; do
  INPUT_FILE="$INPUT_BASE_DIR/${TASK}_bm25_top_100.json"
  TASK_OUTPUT_DIR="$OUTPUT_ROOT/$TASK"

  if [[ ! -f "$INPUT_FILE" ]]; then
    echo "Missing input file: $INPUT_FILE" >&2
    exit 1
  fi

  mkdir -p "$TASK_OUTPUT_DIR"
  echo "[run] task=$TASK"
  echo "      input=$INPUT_FILE"
  echo "      output=$TASK_OUTPUT_DIR"

  RANKGPT_VLLM_MAX_MODEL_LEN="$RANKGPT_VLLM_MAX_MODEL_LEN" \
  python "$SCRIPT_DIR/rankgpt_experiments.py" \
    --input_file "$INPUT_FILE" \
    --output_dir "$TASK_OUTPUT_DIR" \
    --llm_name "$LLM_NAME" \
    --seed 42 \
    --truncate_by_space 400 \
    --actual_topk 100 \
    --rerank_sliding_window_size 20 \
    --rerank_sliding_window_stride 10
done
