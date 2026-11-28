# DiNBV-Grasp

Implementation of **DiNBV-Grasp: Real-Time, Distance-Aware Two-Stage Next-Best-View Planning for Robotic Grasping**.

- **Stage I — Global Semantic NBV:** VGGT scene reconstruction, SAM3 depth-corrected target visibility, Qwen3-VL-32B teacher labels, a frozen DINOv3/CLIP student, and visibility-adaptive geometric/semantic/execution scoring.
- **Stage II — Distance-Aware Local Refinement:** a 1035D observation scorer keeps the highest-scoring RGB-D frame during approach and stops at `tau=0.8` or `d_min=0.15 m`.

![DiNBV-Grasp framework](assets/framework.png)

## Stage II representation and objective

Each observation contains:

- 512D DINOv3-Base (`vit_base_patch16_dinov3.lvd1689m`) visual features, using a fixed orthogonal projection from 768D;
- 10D statistics computed from numeric depth, not a colorized depth image;
- 1D min-max normalized distance within the configured sensing range;
- 512D CLIP ViT-B/32 text embedding of the category name.

The scorer is trained for 50 epochs with Adam, learning rate `1e-4`, batch size 128, BCE, scene-level ranking weight `1.0`, pairwise contrastive weight `0.5`, and margin `0.2`. Batches are balanced between successful and failed independent grasp executions. The RGB and text encoders remain frozen.

The simulation label is recomputed from the saved initial/final target positions as `abs(final - initial) > 0.1`. Legacy result files are read-only; they are not rewritten during training.

## Setup

The Stage II workflow uses `DiNBV_Grasp_sim/requirements.txt`. Start commands below from `DiNBV_Grasp_sim/` unless a different working directory is shown.

```bash
conda activate dinbv_grasp
pip install -r requirements.txt
```

Stage I additionally requires the official [VGGT](https://github.com/facebookresearch/vggt) and [SAM3](https://github.com/facebookresearch/sam3) packages and checkpoints. They are optional runtime integrations and are not silently installed into the Stage II environment. Current SAM3 requires Python 3.12+, PyTorch 2.7+, and a compatible CUDA version; use an isolated environment. Qwen3-VL labels are requested through an OpenAI-compatible serving endpoint, so the 32B teacher does not need to share the student/training process.

## Data and independent grasp labels

Place PartNet-Mobility under `data_collection/asset/`. Data generation and ManipLLM fine-tuning remain available through:

```bash
cd data_collection/code
bash scripts/gen_data.sh --mode train --distance random --processes 24 --epochs 50 --start 1
bash scripts/gen_data.sh --mode test --distance multi --processes 10 --epochs 10 --start 1

cd ../../train
bash finetune.sh
```

For each scene and distance, run the fixed grasp predictor and reset the simulator to the same initial state before execution. `test/run_batch_evaluate.sh` performs prediction and multi-distance execution. Paths are configurable with `LLAMA_DIR`, `ADAPTER_DIR`, `DATA_DIR`, `OUTPUT_DIR`, `ASSET_DIR`, `GPU_IDS`, and `NUM_PROCESSES`.

## Stage II training and evaluation

### 1. Create leakage-free splits

The manifest assigns 20 categories to 12/4/4 train/validation/test category splits. Within the 12 training categories, object instances are divided 70%/15%/15%; their scenes and trajectories stay in the same split. Test Seen uses held-out instances from training categories, while Test Unseen uses held-out categories.

```bash
cd hybrid_distance_selector
python create_data_split.py \
  --eval_dir ../test/test_results/distance_eval_results \
  --data_dir ../data_collection/data/test_data_camera_distances \
  --categories CATEGORY_01 CATEGORY_02 CATEGORY_03 CATEGORY_04 CATEGORY_05 \
               CATEGORY_06 CATEGORY_07 CATEGORY_08 CATEGORY_09 CATEGORY_10 \
               CATEGORY_11 CATEGORY_12 CATEGORY_13 CATEGORY_14 CATEGORY_15 \
               CATEGORY_16 CATEGORY_17 CATEGORY_18 CATEGORY_19 CATEGORY_20 \
  --output results/split_seed42.json
```

If `--categories` is omitted, the 20 most frequent categories are selected. Supply the paper's category list for an exact reproduction.

### 2. Extract features

```bash
python extract_features_with_clip.py \
  --eval_dir ../test/test_results/distance_eval_results \
  --data_dir ../data_collection/data/test_data_camera_distances \
  --output_dir results/features_dinov3_base \
  --distance_min 1.0 --distance_max 6.0 \
  --depth_mode sapien --device cuda
```

`--depth_mode sapien` linearizes SAPIEN depth using each camera's near/far planes before computing statistics. Feature output is separate from the source labels. Distances present in the data are discovered rather than assumed to be a complete 0.1m sweep.

### 3. Train

```bash
CUDA_VISIBLE_DEVICES=0 python train_distance_discriminator.py \
  --eval_dir ../test/test_results/distance_eval_results \
  --feature_dir results/features_dinov3_base \
  --split_file results/split_seed42.json \
  --output_dir ../models/discriminator_seed42 \
  --epochs 50 --batch_size 128 --lr 1e-4 \
  --rank_weight 1.0 --contrastive_weight 0.5 --margin 0.2 \
  --seed 42 --device cuda
```

The best checkpoint is selected by validation scene-level Top-1 accuracy, with validation BCE as the tie-breaker. Test Seen and Test Unseen are not used for model selection or heuristic priors.

### 4. Evaluate the online policy

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark_distance_selector.py \
  --eval_dir ../test/test_results/distance_eval_results \
  --feature_dir results/features_dinov3_base \
  --split_file results/split_seed42.json \
  --discriminator ../models/discriminator_seed42/discriminator_best.pth \
  --output results/benchmark_seed42.json \
  --tau 0.8 --d_min 0.15 --device cuda --seed 42
```

The benchmark visits observations from far to near, retains the highest score, and applies the paper's stopping rule. It reports Ours, Random, Nearest, Heuristic, and Oracle ASR for both test splits. Cached-feature timing covers the discriminator forward pass after 10 warm-up passes; it is not the paper's end-to-end 47.82ms DINOv3 latency. Repeat training/evaluation with three seeds for paper-style averaging.

`online_selector.py` exposes the same policy for live RGB-D streams. `hybrid_distance_selector.py` remains as a compatibility import, but Ours no longer mixes heuristic or history scores into the learned probability.

## Stage I training and execution

Generate teacher labels for rendered candidates with the exact paper prompt:

```bash
python -m global_nbv.teacher \
  --image_dir PATH/TO/RENDERS \
  --instruction "Grasp the mouse" \
  --base_url http://SERVER:PORT/v1 \
  --output results/teacher_scores.jsonl
```

Distill the scores into the student:

```bash
python -m global_nbv.train_student \
  --labels results/teacher_scores.jsonl \
  --output_dir models/semantic_student \
  --epochs 50 --batch_size 32 --lr 1e-4
```

`global_nbv/` contains:

- `scene.py`: hemispherical candidate generation, VGGT world-point integration, RGB-D free/occupied/unknown voxels, unknown-space ray casting, and candidate rendering;
- `visibility.py`: SAM3 text masks and `|M| / A_ref * (z / z_ref)^2` visibility;
- `planner.py`: feasible-view filtering, per-step score normalization, execution cost `exp(-kappa * motion_cost)`, and the two visibility regimes;
- `pipeline.py`: initial view plus at most five exploration views, visibility stop at 0.75, feasible initial-grasp gating, Stage II refinement, and safe abort;
- `teacher.py`, `student.py`, and `train_student.py`: Qwen3-VL supervision and the frozen-encoder student.

Connect `RobotBackend` to ROS2/MoveIt2 and Contact-GraspNet for the real robot. IK, collision, and safety flags must come from that backend; candidate poses are never assumed executable merely because their visual score is high.

The paper does not specify numeric `alpha/beta/gamma` values, `kappa`, or student optimization settings. The configurable defaults are `(0.70, 0.15, 0.15)` below visibility 0.2, `(0.25, 0.50, 0.25)` from 0.2 to 0.75, `kappa=1`, and MSE/Adam (`1e-4`, batch 32, 50 epochs). These are implementation choices, not claimed paper constants.

## Simulation testing

`test/test.sh` runs ManipLLM inference, SAPIEN execution, and ASR calculation. It uses `DINBV_DISPLACEMENT_THRESHOLD=0.1` by default. `test_one_distance_clean.py` and `test_one_stick_clean.py` use the same criterion when generating new labels.

## Server verification notes — 2026-11-27

On `172.23.148.63`, the reusable Stage II environment is `/home/xzl/miniconda3/envs/manipllm`; it contains SAPIEN, PyTorch 2.0.1, timm 1.0.22, and OpenCLIP. Reusable assets are under `/data1/xzl/ManipLLM_backup_20260310` (PartNet assets, RGB-D data, LLaMA/Adapter checkpoints, and multi-distance results). Other reference projects remain read-only sources for comparisons.

At inspection time, GPU 0 had about 15GB free; GPUs 1 and 2 were fully occupied by unrelated jobs. Outbound connections to Hugging Face, its tested mirror, and GitHub timed out. DINOv3-Base, VGGT, SAM3, and Qwen3-VL-32B weights were not present in the inspected caches. Only 67 valid scenes had both reusable raw RGB-D and independent per-distance labels. These constraints prevent claiming full paper reproduction or real-robot results without additional assets.

### Completed validation and bounded pilot — 2026-11-28

All outputs are isolated under `/data1/xzl/DiNBV-Grasp/DiNBV_Grasp_sim/test/test_results/`; reference data and previous result files were not modified.

- Core checks passed for stopping thresholds, strict displacement labels, split isolation, depth conversion, checkpoint save/reload, voxel boundaries, sticky target detection, two-stage execution, and safe abort.
- A real SAPIEN execution using `100172_Pliers_8_pulling_0` completed through `xvfb-run`. The saved displacement was `0.2714336 > 0.1`, so `mani_succ=true`. See `sapien_smoke_20261127_xvfb/`.
- The paper ViT-Base architecture was exercised without pretrained weights on one real scene, producing 11 finite 1035D features. This was only a shape/I/O check, not a trained-model experiment.
- The bounded numerical pilot used the cached pretrained `convnext_tiny.dinov3_lvd1689m` substitute because the paper ViT-Base checkpoint was unavailable. It produced 507 valid features over 67 scenes. The 20-category manifest assigned 220/99/53/79 observations to train/validation/Test Seen/Test Unseen.
- Three 50-epoch runs (seeds 42, 43, 44) completed with the paper's Stage II optimizer and loss settings. Every best checkpoint was reloaded by the online benchmark with no missing test features.

Warm-up benchmark means across the three seeds (sample standard deviation shown where non-zero):

| Split | Ours ASR | Random ASR | Nearest ASR | Heuristic ASR | Oracle ASR | Test scenes |
|---|---:|---:|---:|---:|---:|---:|
| Test Seen | 50.00% | 54.17% ± 7.22 | 62.50% | 50.00% | 62.50% | 8 |
| Test Unseen | 77.78% | 70.37% ± 6.42 | 77.78% | 77.78% | 100.00% | 9 |

Ours averaged 6.625/8.778 Stage II observations and 2.18/1.77ms discriminator forward time on Test Seen/Test Unseen. These tiny, substitute-backbone results do **not** reproduce or validate the paper's reported improvements: Ours is below Nearest on Test Seen and ties Nearest/Heuristic on Test Unseen. The timing excludes DINOv3/CLIP extraction.

The pilot run is `paper_pilot_20261127/`; the final aggregate is `results/benchmark_convnext_full_warmup_summary.json`, and per-seed logs/checkpoints are under `models/full_convnext_tiny_seed{42,43,44}/`. Earlier GLFW and run-metadata failures are retained in separate output directories rather than overwritten.

Full ViT-Base training, the paper-scale 40k-success/40k-failure dataset, five manipulation backends, VGGT/SAM3/Qwen3-VL distillation, and physical Franka/ROS2 experiments remain unverified pending the missing datasets, model assets, network access, and robot hardware.

## Acknowledgements

This project builds on ManipLLM, LLaMA-Adapter, Where2Act, DINOv3, OpenCLIP, VGGT, SAM3, Qwen3-VL, and Contact-GraspNet. See `DiNBV-Grasp.pdf` for the method and evaluation protocol.

## License

MIT; see `LICENSE`. Third-party models and assets retain their own licenses and access requirements.
