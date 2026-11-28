#!/usr/bin/env bash
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-../train/ckpts/llama_model_weights}"
ADAPTER_DIR="${ADAPTER_DIR:-../train/exp/train_ckpts/checkpoint-9.pth}"
DATA_DIR="${DATA_DIR:-../data_collection/data/test_data_camera_distances_v2}"
OUTPUT_DIR="${OUTPUT_DIR:-./test_results/distance_eval_results_test_v2}"
GPU_IDS="${GPU_IDS:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-10}"
export DINBV_ASSET_DIR="${ASSET_DIR:-../data_collection/asset}"
export DINBV_DISPLACEMENT_THRESHOLD="${DINBV_DISPLACEMENT_THRESHOLD:-0.1}"

NUM_GPUS="$(python -c 'import sys; print(len(sys.argv[1].split(",")))' "${GPU_IDS}")"
CUDA_VISIBLE_DEVICES="${GPU_IDS}" python batch_evaluate_distances.py \
  --llama_dir "${LLAMA_DIR}" \
  --adapter_dir "${ADAPTER_DIR}" \
  --data_dir "${DATA_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --action pulling \
  --num_gpus "${NUM_GPUS}"

python test_multi_distance_in_sapien.py \
  --data_dir "${DATA_DIR}" \
  --out_dir "${OUTPUT_DIR}" \
  --num_processes "${NUM_PROCESSES}" \
  --no_gui
