#!/usr/bin/env bash
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-../train/ckpts/llama_model_weights}"
ADAPTER_DIR="${ADAPTER_DIR:-../train/exp/train_ckpts/checkpoint-9.pth}"
DATA_DIR="${DATA_DIR:-../data_collection/data/test_data}"
OUTPUT_DIR="${OUTPUT_DIR:-./test_results/manipllm}"
ACTION="${ACTION:-pulling}"
NUM_PROCESSES="${NUM_PROCESSES:-10}"
GPU_ID="${GPU_ID:-0}"
export DINBV_ASSET_DIR="${ASSET_DIR:-../data_collection/asset}"
export DINBV_DISPLACEMENT_THRESHOLD="${DINBV_DISPLACEMENT_THRESHOLD:-0.1}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python test_llama.py \
  --llama_dir "${LLAMA_DIR}" \
  --adapter_dir "${ADAPTER_DIR}" \
  --data_dir "${DATA_DIR}" \
  --out_dir "${OUTPUT_DIR}" \
  --action "${ACTION}"

python test_entireprocess_in_sapien.py \
  --data_dir "${DATA_DIR}" \
  --num_processes "${NUM_PROCESSES}" \
  --out_dir "${OUTPUT_DIR}" \
  --no_gui \
  --use_mask False

python cal_test_mani_succ_rate.py \
  --primact_type "${ACTION}" \
  --data_dir "${OUTPUT_DIR}"
