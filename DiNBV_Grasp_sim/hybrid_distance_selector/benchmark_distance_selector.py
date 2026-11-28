import json
import os
import time
from argparse import ArgumentParser

import numpy as np
import torch

from distance_discriminator import load_distance_discriminator
from evaluation import (
    discover_distance_results,
    feature_path,
    load_split_manifest,
    load_success_label,
    sample_metadata,
)
from heuristic_selector import HeuristicDistanceSelector
from online_selector import BestObservationTracker
from train_distance_discriminator import ContrastiveDistanceDataset


def load_scene(eval_dir, feature_dir, sample_name, feature_prefix, displacement_threshold):
    observations = []
    results = discover_distance_results(os.path.join(eval_dir, sample_name))
    for distance, result_path in sorted(results.items(), reverse=True):
        path = feature_path(feature_dir, sample_name, feature_prefix, distance)
        if not os.path.exists(path):
            continue
        features = np.load(path)
        if features.shape != (1035,):
            raise ValueError("Expected 1035D features at %s, got %s" % (path, features.shape))
        observations.append({
            "distance": float(distance),
            "features": features,
            "success": load_success_label(result_path, displacement_threshold),
        })
    return observations


def score_observation(model, features, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.no_grad():
        tensor = torch.as_tensor(features, dtype=torch.float32, device=device).unsqueeze(0)
        score = float(model(tensor).item())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return score, (time.perf_counter() - started) * 1000.0


def empty_method_result():
    return {"success": [], "views": [], "frame_time_ms": [], "selections": []}


def evaluate_split(model, eval_dir, feature_dir, sample_names, feature_prefix,
                   displacement_threshold, heuristic, device, tau, d_min, seed):
    methods = {name: empty_method_result() for name in (
        "ours", "random", "nearest", "heuristic", "oracle"
    )}
    rng = np.random.RandomState(seed)
    skipped = 0
    for sample_name in sample_names:
        observations = load_scene(
            eval_dir, feature_dir, sample_name, feature_prefix, displacement_threshold
        )
        if not observations:
            skipped += 1
            continue
        category = sample_metadata(sample_name)["category"]
        tracker = BestObservationTracker(tau=tau, d_min=d_min)
        stopped = False
        for observation in observations:
            score, elapsed = score_observation(model, observation["features"], device)
            update = tracker.update(observation["distance"], score, observation)
            methods["ours"]["frame_time_ms"].append(elapsed)
            if update.should_stop:
                stopped = True
                break
        selected = tracker.best_payload
        methods["ours"]["success"].append(float(selected["success"]))
        methods["ours"]["views"].append(tracker.views)
        methods["ours"]["selections"].append({
            "sample": sample_name, "distance": selected["distance"],
            "score": tracker.best_score, "success": selected["success"],
            "views": tracker.views, "stopped": stopped,
        })

        choices = {
            "random": observations[int(rng.randint(len(observations)))],
            "nearest": min(observations, key=lambda item: item["distance"]),
            "heuristic": max(observations, key=lambda item: heuristic.score(
                item["features"], item["distance"], category
            )),
            "oracle": max(observations, key=lambda item: item["success"]),
        }
        for method, observation in choices.items():
            methods[method]["success"].append(float(observation["success"]))
            methods[method]["views"].append(len(observations))
            methods[method]["selections"].append({
                "sample": sample_name, "distance": observation["distance"],
                "success": observation["success"],
            })
    return methods, skipped


def summarize(methods):
    summary = {}
    for method, values in methods.items():
        count = len(values["success"])
        summary[method] = {
            "asr_percent": 100.0 * float(np.mean(values["success"])) if count else None,
            "scene_count": count,
            "average_stage2_observations": float(np.mean(values["views"])) if count else None,
            "average_discriminator_ms_per_frame": (
                float(np.mean(values["frame_time_ms"])) if values["frame_time_ms"] else None
            ),
            "selections": values["selections"],
        }
    return summary


def main():
    parser = ArgumentParser(description="Evaluate online distance-aware view selection on independent grasp outcomes")
    parser.add_argument("--eval_dir", required=True)
    parser.add_argument("--feature_dir", required=True)
    parser.add_argument("--split_file", required=True)
    parser.add_argument("--discriminator", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--feature_prefix", default="features_dinov3_base_clip_")
    parser.add_argument("--displacement_threshold", type=float, default=0.1)
    parser.add_argument("--tau", type=float, default=0.8)
    parser.add_argument("--d_min", type=float, default=0.15)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup_steps", type=int, default=10)
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    model, checkpoint = load_distance_discriminator(args.discriminator, device)
    manifest = load_split_manifest(args.split_file)
    training_dataset = ContrastiveDistanceDataset(
        args.eval_dir, manifest["splits"]["train"], args.feature_dir,
        args.feature_prefix, args.displacement_threshold,
    )
    heuristic = HeuristicDistanceSelector(training_dataset)
    if not training_dataset.samples:
        raise RuntimeError("Warmup and heuristic priors require training observations")
    for _ in range(args.warmup_steps):
        score_observation(model, training_dataset.samples[0]["features"], device)
    results = {
        "config": vars(args),
        "checkpoint_epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
        "timing_scope": "discriminator forward only; DINOv3/CLIP features are precomputed",
        "label_definition": "absolute target displacement > %.3f" % args.displacement_threshold,
        "splits": {},
    }
    for split_name in ("test_seen", "test_unseen"):
        methods, skipped = evaluate_split(
            model, args.eval_dir, args.feature_dir, manifest["splits"][split_name],
            args.feature_prefix, args.displacement_threshold, heuristic,
            device, args.tau, args.d_min, args.seed,
        )
        results["splits"][split_name] = summarize(methods)
        results["splits"][split_name]["skipped_missing_features"] = skipped
        print("\n%s (skipped=%d)" % (split_name, skipped))
        for method, values in results["splits"][split_name].items():
            if method == "skipped_missing_features":
                continue
            print("%-10s ASR=%s scenes=%d" % (
                method, values["asr_percent"], values["scene_count"]
            ))
    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(results, handle, indent=2)
    print("Saved %s" % args.output)


if __name__ == "__main__":
    main()
