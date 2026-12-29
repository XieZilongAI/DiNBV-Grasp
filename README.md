# DiNBV-Grasp

[DiNBV-Grasp: Real-Time, Distance-Aware Two-Stage Next-Best-View Planning for Robotic Grasping](https://arxiv.org/abs/2611.36201)

DiNBV-Grasp selects camera views for robotic grasping in two stages. First, the robot explores the scene to find a clear view of the target. As the gripper approaches, a distance-aware selector compares RGB-D observations and chooses one to refine the grasp before execution.

Use the **two-stage Panda pipeline** for a closed-loop simulation. If you already have RGB-D frames captured along an approach, use the **recorded approach** workflow to run contact selection and a single pull.

## Setup

Use Linux with an NVIDIA GPU, Xvfb and xauth. Create the SAPIEN environment and run the commands below from `DiNBV_Grasp_sim`.

```bash
git clone https://github.com/XieZilongAI/DiNBV-Grasp.git
cd DiNBV-Grasp/DiNBV_Grasp_sim
conda create -n dinbv_grasp python=3.8 -y
conda activate dinbv_grasp
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

The repository excludes datasets and model weights. Provide PartNet-Mobility assets with `<object_id>/mobility.urdf`, model weights, and a Python interpreter with SAM3 installed. Make the DINOv3 ViT-B/16 weights available to timm. Use absolute paths and a new output directory for each invocation.

```bash
export ASSET_DIR=/path/to/partnet_mobility
export MODEL_DIR=/path/to/models
export SEGMENTER_PYTHON=/path/to/sam3/bin/python
export RECORD_NAME="RECORD_NAME"
export GPU_ID=0
```

## Run the two-stage Panda pipeline

Use a full Panda URDF, a VGGT renderer environment with the packages in `global_nbv/requirements_renderer.txt`, and cached OpenCLIP ViT-B/32 weights. Choose a record from `test_seen` or `test_unseen` and a separate successful, unoccluded reference record of the same category from the split manifest. The data directory contains one folder per record with its `result.json`.

```bash
export CUDA_VISIBLE_DEVICES="$GPU_ID"
xvfb-run -a python -m global_nbv.run_sapien_closed_loop \
  --data_dir /path/to/records --asset_dir "$ASSET_DIR" \
  --record_name "$RECORD_NAME" --reference_record "REFERENCE_RECORD_NAME" \
  --split_file /path/to/split.json --robot_urdf /path/to/panda.urdf \
  --llama_dir "$MODEL_DIR/llama_model_weights" --adapter_dir "$MODEL_DIR/checkpoint.pth" \
  --student_checkpoint "$MODEL_DIR/student.pt" --discriminator "$MODEL_DIR/discriminator.pt" \
  --vggt_checkpoint "$MODEL_DIR/vggt.pt" --sam3_checkpoint "$MODEL_DIR/sam3.pt" \
  --renderer_python /path/to/vggt/bin/python --segmenter_python "$SEGMENTER_PYTHON" \
  --renderer_gpu 1 --segmenter_gpu 2 --output_dir "$PWD/outputs/panda"
```

Set the renderer and segmenter GPU indices to available devices. Use `--initial_distance` to specify a reachable starting camera distance in metres.

A completed run writes a summary to `outputs/panda/summary.json` and the per-scene result to `outputs/panda/$RECORD_NAME/result.json`.

## Run ManipLLM on a recorded RGB-D approach

Set `DATA_ROOT` to the parent of `data/`. Each `data/$RECORD_NAME/` folder needs `result.json` and matching frames for the approach grid, such as `camera_rgb_dist6.000m.png`, `camera_depth_dist6.000m.npy` and `camera_metadata_dist6.000m.json`.

Arrange the inference files under `$MODEL_DIR`. The adapter, approach weights and policies must belong to the same model bundle.

```text
llama_model_weights/{tokenizer.model,7B/params.json,7B/consolidated.00.pth}
checkpoint.pth
ViT-L-14-336px.pt
sam3.pt
approach/{selection.json,local_42.npz,local_43.npz,local_44.npz}
semantic/policy.json
field/{policy.json,head.npz}
wheel/policy.json
specialist/policy.json
rerank/model/{heads.pt,model.json}
rerank/validation/policy.json
rerank/pairval/policy.json
focus/adapter.pt
```

```bash
export DATA_ROOT=/path/to/rgbd
export OUTPUT_DIR="$PWD/outputs/grasp"
bash run_grasp.sh
```

The launcher selects an observation, refines the contact using handle and clearance cues, executes one pull in SAPIEN and writes `$OUTPUT_DIR/grasp/result.json`.

## Acknowledgements

This project builds on ManipLLM, LLaMA-Adapter, Where2Act, DINOv3, OpenCLIP, VGGT, SAM3, Qwen3-VL, and Contact-GraspNet. See the [DiNBV-Grasp paper](https://arxiv.org/abs/2611.36201) for details of the method.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{xie2026dinbvgrasp,
  title = {{DiNBV-Grasp}: Real-Time, Distance-Aware Two-Stage Next-Best-View Planning for Robotic Grasping},
  author = {Xie, Zilong and Gong, Jingyu and Tan, Xin and Zhang, Zhizhong and Qu, Yanyun and Ma, Lizhuang and Xie, Yuan},
  year = {2026},
  eprint = {2611.36201},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2611.36201}
}
```
