import json
import os
import time
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from category_encoding import category_to_clip_embedding, extract_category_from_sample_name
from evaluation import discover_distance_results, list_eval_samples
from feature_extractor import DINOv3BaseFeatureExtractor


def camera_intrinsics(data_sample_dir, sample_name, distance):
    candidates = [
        os.path.join(data_sample_dir, "camera_metadata_dist%.1fm.json" % distance),
        os.path.join(data_sample_dir, "result.json"),
    ]
    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path, "r") as handle:
            metadata = json.load(handle)
        metadata = metadata.get("camera_metadata", metadata)
        return float(metadata.get("near", 0.1)), float(metadata.get("far", 100.0))
    return 0.1, 100.0


def extract_features_for_sample(eval_dir, data_dir, output_dir, sample_name,
                                extractor, clip_embedding, feature_prefix):
    features = {}
    data_sample_dir = os.path.join(data_dir, sample_name)
    results = discover_distance_results(os.path.join(eval_dir, sample_name))
    for distance in sorted(results):
        image_path = os.path.join(
            data_sample_dir, "camera_rgb_dist%.1fm.png" % distance
        )
        depth_path = os.path.join(
            data_sample_dir, "camera_depth_dist%.1fm.npy" % distance
        )
        if not os.path.exists(image_path) or not os.path.exists(depth_path):
            continue
        near, far = camera_intrinsics(data_sample_dir, sample_name, distance)
        image = np.asarray(Image.open(image_path).convert("RGB"))
        depth = np.load(depth_path)
        visual_depth_distance = extractor.extract(
            image, depth, distance, near=near, far=far
        )
        if visual_depth_distance.shape != (523,):
            raise RuntimeError("Expected 523D visual/depth/distance features")
        features[distance] = np.concatenate([
            visual_depth_distance, clip_embedding
        ]).astype(np.float32)

    sample_output_dir = os.path.join(output_dir, sample_name)
    os.makedirs(sample_output_dir, exist_ok=True)
    for distance, values in features.items():
        np.save(os.path.join(
            sample_output_dir, "%sdist%.1f.npy" % (feature_prefix, distance)
        ), values)
    return features


def main():
    parser = ArgumentParser(description="Extract paper-aligned 1035D RGB-D/distance/category features")
    parser.add_argument("--eval_dir", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model_name", default="vit_base_patch16_dinov3.lvd1689m")
    parser.add_argument("--feature_prefix", default="features_dinov3_base_clip_")
    parser.add_argument("--distance_min", type=float, default=1.0)
    parser.add_argument("--distance_max", type=float, default=6.0)
    parser.add_argument("--depth_mode", choices=("sapien", "metric", "normalized"), default="sapien")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no_pretrained", action="store_true")
    args = parser.parse_args()

    extractor = DINOv3BaseFeatureExtractor(
        device=args.device, model_name=args.model_name,
        pretrained=not args.no_pretrained,
        distance_range=(args.distance_min, args.distance_max),
        depth_mode=args.depth_mode,
    )
    samples = list_eval_samples(args.eval_dir, args.data_dir)
    if args.limit is not None:
        samples = samples[:args.limit]
    os.makedirs(args.output_dir, exist_ok=True)
    config = vars(args).copy()
    config["feature_dim"] = 1035
    config["samples"] = samples
    with open(os.path.join(args.output_dir, "feature_config.json"), "w") as handle:
        json.dump(config, handle, indent=2)

    total_features = 0
    total_samples = 0
    started = time.perf_counter()
    for sample_name in tqdm(samples, desc="Extracting 1035D features"):
        category = extract_category_from_sample_name(sample_name)
        clip_embedding = category_to_clip_embedding(category, device=args.device)
        features = extract_features_for_sample(
            args.eval_dir, args.data_dir, args.output_dir, sample_name,
            extractor, clip_embedding, args.feature_prefix,
        )
        if features:
            total_samples += 1
            total_features += len(features)
    elapsed = time.perf_counter() - started
    print("Completed: %d scenes, %d features, 1035D" % (total_samples, total_features))
    print("Extraction wall time: %.3fs (%.3fs/feature including I/O)" % (
        elapsed, elapsed / max(1, total_features)
    ))
    if args.device.startswith("cuda") and torch.cuda.is_available():
        print("Peak CUDA memory: %.3f GiB" % (
            torch.cuda.max_memory_allocated() / 1024 ** 3
        ))


if __name__ == "__main__":
    main()
