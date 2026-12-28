#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the directory containing data/}"
: "${ASSET_DIR:?Set ASSET_DIR to the PartNet-Mobility directory}"
: "${MODEL_DIR:?Set MODEL_DIR to the model directory}"
: "${SEGMENTER_PYTHON:?Set SEGMENTER_PYTHON to the SAM3 interpreter}"
: "${RECORD_NAME:?Set RECORD_NAME to the scene folder name}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a new output directory}"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

[[ -x "$SEGMENTER_PYTHON" ]] || { echo "Cannot execute $SEGMENTER_PYTHON" >&2; exit 1; }
[[ -d "$DATA_ROOT/data/$RECORD_NAME" && -d "$ASSET_DIR" ]] || { echo "Scene or asset directory missing" >&2; exit 1; }
for file in llama_model_weights/tokenizer.model llama_model_weights/7B/params.json \
    llama_model_weights/7B/consolidated.00.pth checkpoint.pth ViT-L-14-336px.pt sam3.pt \
    approach/selection.json semantic/policy.json field/policy.json field/head.npz \
    wheel/policy.json specialist/policy.json rerank/model/heads.pt rerank/model/model.json \
    rerank/validation/policy.json rerank/pairval/policy.json focus/adapter.pt; do
    [[ -s "$MODEL_DIR/$file" ]] || { echo "Missing $MODEL_DIR/$file" >&2; exit 1; }
done

mkdir -p -- "$(dirname "$OUTPUT_DIR")"
mkdir -- "$OUTPUT_DIR"
python "$root/test/live_contact_sweep.py" \
    --data "$DATA_ROOT/data" --scene "$RECORD_NAME" --assets "$ASSET_DIR" \
    --llama_dir "$MODEL_DIR/llama_model_weights" --adapter "$MODEL_DIR/checkpoint.pth" \
    --run "$MODEL_DIR/approach" --mode full --export_for_semantic_pull --out "$OUTPUT_DIR/sweep"

xvfb-run -a python "$root/test/live_semantic_pull.py" \
    --root "$DATA_ROOT" --assets "$ASSET_DIR" --sweep "$OUTPUT_DIR/sweep/$RECORD_NAME" \
    --sam_python "$SEGMENTER_PYTHON" --checkpoint "$MODEL_DIR/sam3.pt" \
    --policy "$MODEL_DIR/semantic/policy.json" --field_weights "$MODEL_DIR/field/head.npz" \
    --field_policy "$MODEL_DIR/field/policy.json" --wheel_policy "$MODEL_DIR/wheel/policy.json" \
    --specialist_policy "$MODEL_DIR/specialist/policy.json" --rerank_run "$MODEL_DIR/rerank" \
    --focus_adapter "$MODEL_DIR/focus/adapter.pt" --focus_checkpoint "$MODEL_DIR/checkpoint.pth" \
    --focus_clip "$MODEL_DIR/ViT-L-14-336px.pt" --handles --out "$OUTPUT_DIR/grasp"
