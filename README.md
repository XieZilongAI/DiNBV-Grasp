# DiNBV-Grasp

Implementation of **DiNBV-Grasp: Real-Time, Distance-Aware Two-Stage Next-Best-View Planning for Robotic Grasping**.

DiNBV-Grasp combines global semantic next-best-view planning with distance-aware local refinement. The first stage selects informative viewpoints for target observation, and the second stage selects an RGB-D observation during the grasp approach.

![DiNBV-Grasp framework](assets/framework.png)

## Installation

Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/XieZilongAI/DiNBV-Grasp.git
cd DiNBV-Grasp
conda create -n dinbv_grasp python=3.10 -y
conda activate dinbv_grasp
cd DiNBV_Grasp_sim
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended for model inference.

## Prepare assets

Before running the program, prepare the following resources:

- PartNet-Mobility assets under `DiNBV_Grasp_sim/data_collection/asset/`.
- RGB-D input data under `DiNBV_Grasp_sim/data_collection/data/test_data/`.
- LLaMA model weights and the fine-tuned adapter checkpoint.

The asset and data directories are not included in this repository.

## Run

From `DiNBV_Grasp_sim/test/`, start the main simulation pipeline with:

```bash
LLAMA_DIR=/path/to/llama_model_weights \
ADAPTER_DIR=/path/to/checkpoint-9.pth \
DATA_DIR=/path/to/test_data \
ASSET_DIR=/path/to/partnet_mobility \
OUTPUT_DIR=./test_results/manipllm \
GPU_ID=0 \
NUM_PROCESSES=10 \
ACTION=pulling \
bash test.sh
```

The script runs grasp prediction, executes the predicted actions in SAPIEN, and saves the results under `OUTPUT_DIR`.

- `LLAMA_DIR`: directory containing the LLaMA model weights.
- `ADAPTER_DIR`: path to the fine-tuned adapter checkpoint.
- `DATA_DIR`: directory containing the RGB-D input data.
- `ASSET_DIR`: directory containing the PartNet-Mobility assets.
- `OUTPUT_DIR`: directory where results will be saved.
- `GPU_ID`: GPU used for model inference.
- `NUM_PROCESSES`: number of parallel SAPIEN execution processes.
- `ACTION`: action type; the default is `pulling`.

## Acknowledgements

This project builds on ManipLLM, LLaMA-Adapter, Where2Act, DINOv3, OpenCLIP, VGGT, SAM3, Qwen3-VL, and Contact-GraspNet. See the [DiNBV-Grasp paper](https://arxiv.org/abs/2611.36201) for details of the method.

## License

This project is released under the MIT License. See `LICENSE` for details. Third-party models and assets retain their own licenses and access requirements.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{xie2026dinbvgrasp,
  title = {{DiNBV-Grasp}: Real-Time, Distance-Aware Two-Stage Next-Best-View Planning for Robotic Grasping},
  author = {Xie, Zilong and Gong, Jingyu and Tan, Xin and Zhang, Zhizhong and Qu, Yanyun and Ma, Lizhuang and Xie, Yuan},
  year = {2026},
  eprint = {2611.36201},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.36201}
}
```
