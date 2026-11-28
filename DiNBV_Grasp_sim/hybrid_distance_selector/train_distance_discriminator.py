import json
import math
import os
import random
import time
from argparse import ArgumentParser
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Sampler

from distance_discriminator import DistanceDiscriminator
from evaluation import (
    discover_distance_results,
    feature_path,
    load_split_manifest,
    load_success_label,
)


class ContrastiveDistanceDataset(Dataset):
    def __init__(self, eval_dir: str, sample_names: List[str],
                 feature_dir: Optional[str] = None,
                 feature_prefix: str = "features_dinov3_base_clip_",
                 displacement_threshold: float = 0.1):
        self.eval_dir = eval_dir
        self.feature_dir = feature_dir or eval_dir
        self.feature_prefix = feature_prefix
        self.displacement_threshold = displacement_threshold
        self.samples = []
        self.scene_data = {}
        self.mixed_scene_names = []
        for sample_name in sample_names:
            results = discover_distance_results(os.path.join(eval_dir, sample_name))
            scene_samples = []
            for distance, result_path in sorted(results.items()):
                path = feature_path(
                    self.feature_dir, sample_name, feature_prefix, distance
                )
                if not os.path.exists(path):
                    continue
                features = np.load(path)
                if features.shape != (1035,):
                    raise ValueError("Expected 1035D features at %s, got %s" % (path, features.shape))
                success = load_success_label(result_path, displacement_threshold)
                sample = {
                    "sample_name": sample_name,
                    "distance": float(distance),
                    "features": features,
                    "success": success,
                    "label": float(success),
                }
                self.samples.append(sample)
                scene_samples.append(sample)
            if scene_samples:
                self.scene_data[sample_name] = scene_samples
                labels = {sample["success"] for sample in scene_samples}
                if labels == {False, True}:
                    self.mixed_scene_names.append(sample_name)
        print("Loaded %d observations from %d scenes (%d with both labels)" % (
            len(self.samples), len(self.scene_data), len(self.mixed_scene_names)
        ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        return (
            torch.from_numpy(item["features"]).float(),
            torch.tensor([item["label"]], dtype=torch.float32),
        )

    def scene_tensors(self, sample_name, device):
        scene = self.scene_data[sample_name]
        features = torch.as_tensor(
            np.stack([sample["features"] for sample in scene]),
            dtype=torch.float32, device=device,
        )
        labels = torch.as_tensor(
            [sample["label"] for sample in scene],
            dtype=torch.float32, device=device,
        )
        return features, labels


class BalancedBatchSampler(Sampler):
    def __init__(self, dataset: ContrastiveDistanceDataset, batch_size: int, seed: int):
        if batch_size % 2:
            raise ValueError("Balanced training requires an even batch size")
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.positive = [i for i, sample in enumerate(dataset.samples) if sample["success"]]
        self.negative = [i for i, sample in enumerate(dataset.samples) if not sample["success"]]
        if not self.positive or not self.negative:
            raise ValueError("Training requires both successful and failed grasps")
        self.num_batches = max(1, math.ceil(len(dataset) / batch_size))

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        self.epoch += 1
        half = self.batch_size // 2
        for _ in range(self.num_batches):
            positive = rng.choice(self.positive, half, replace=len(self.positive) < half)
            negative = rng.choice(self.negative, half, replace=len(self.negative) < half)
            batch = np.concatenate([positive, negative])
            rng.shuffle(batch)
            yield batch.tolist()


def evaluate_top1_accuracy(model, dataset, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for scene_samples in dataset.scene_data.values():
            features = np.stack([sample["features"] for sample in scene_samples])
            labels = np.array([sample["success"] for sample in scene_samples])
            scores = model(torch.as_tensor(
                features, dtype=torch.float32, device=device
            )).cpu().numpy().reshape(-1)
            correct += int(labels[int(np.argmax(scores))])
    return correct / len(dataset.scene_data) if dataset.scene_data else 0.0


def evaluate_validation(model, loader, dataset, device, loss_function):
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            predictions = model(features)
            total_loss += float(loss_function(predictions, labels).item()) * labels.size(0)
            correct += int(((predictions > 0.5).float() == labels).sum().item())
            count += labels.size(0)
    return {
        "loss": total_loss / max(1, count),
        "accuracy": correct / max(1, count),
        "top1_accuracy": evaluate_top1_accuracy(model, dataset, device),
    }


def checkpoint_contents(model, optimizer, epoch, args, metrics=None):
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": model.model_config(),
        "input_dim": 1035,
        "training_config": vars(args),
        "metrics": metrics or {},
    }


def train_discriminator(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    manifest = load_split_manifest(args.split_file)
    train_dataset = ContrastiveDistanceDataset(
        args.eval_dir, manifest["splits"]["train"], args.feature_dir,
        args.feature_prefix, args.displacement_threshold,
    )
    validation_dataset = ContrastiveDistanceDataset(
        args.eval_dir, manifest["splits"]["validation"], args.feature_dir,
        args.feature_prefix, args.displacement_threshold,
    )
    if not train_dataset.samples or not validation_dataset.samples:
        raise RuntimeError("Both training and validation observations are required")

    sampler = BalancedBatchSampler(train_dataset, args.batch_size, args.seed)
    train_loader = DataLoader(
        train_dataset, batch_sampler=sampler, num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    model = DistanceDiscriminator(
        input_dim=1035, hidden_dims=(256, 128, 64), num_heads=4, dropout=0.2
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    bce_loss = nn.BCELoss()
    pairwise_loss = nn.MarginRankingLoss(margin=args.margin)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "run_config.json"), "w") as handle:
        json.dump(vars(args), handle, indent=2)

    best_top1 = float("-inf")
    best_validation_loss = float("inf")
    rng = np.random.RandomState(args.seed)
    history_path = os.path.join(args.output_dir, "history.jsonl")
    with open(history_path, "w") as history:
        for epoch in range(args.epochs):
            started = time.time()
            model.train()
            total_loss = 0.0
            total_bce = 0.0
            total_rank = 0.0
            total_contrastive = 0.0
            correct = 0
            count = 0
            for features, labels in train_loader:
                features = features.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                predictions = model(features)
                loss_bce = bce_loss(predictions, labels)
                loss_rank = torch.zeros((), device=device)
                loss_contrastive = torch.zeros((), device=device)
                if train_dataset.mixed_scene_names:
                    scene_name = rng.choice(train_dataset.mixed_scene_names)
                    scene_features, scene_labels = train_dataset.scene_tensors(scene_name, device)
                    scene_scores = model(scene_features).squeeze(-1)
                    success = scene_labels > 0.5
                    failure = ~success
                    success_scores = scene_scores[success]
                    failure_scores = scene_scores[failure]
                    loss_rank = torch.clamp(
                        args.margin - (success_scores.mean() - failure_scores.mean()), min=0.0
                    )
                    positive_index = int(torch.nonzero(success)[0].item())
                    negative_index = int(torch.nonzero(failure)[0].item())
                    loss_contrastive = pairwise_loss(
                        scene_scores[positive_index].reshape(1),
                        scene_scores[negative_index].reshape(1),
                        torch.ones(1, device=device),
                    )
                loss = loss_bce + args.rank_weight * loss_rank + args.contrastive_weight * loss_contrastive
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                batch_size = labels.size(0)
                total_loss += float(loss.item()) * batch_size
                total_bce += float(loss_bce.item()) * batch_size
                total_rank += float(loss_rank.item()) * batch_size
                total_contrastive += float(loss_contrastive.item()) * batch_size
                correct += int(((predictions > 0.5).float() == labels).sum().item())
                count += batch_size

            validation = evaluate_validation(
                model, validation_loader, validation_dataset, device, bce_loss
            )
            metrics = {
                "epoch": epoch + 1,
                "loss": total_loss / count,
                "bce_loss": total_bce / count,
                "rank_loss": total_rank / count,
                "contrastive_loss": total_contrastive / count,
                "train_accuracy": correct / count,
                "validation": validation,
                "seconds": time.time() - started,
            }
            history.write(json.dumps(metrics) + "\n")
            history.flush()
            print(json.dumps(metrics), flush=True)

            is_better = (
                validation["top1_accuracy"] > best_top1
                or (validation["top1_accuracy"] == best_top1
                    and validation["loss"] < best_validation_loss)
            )
            if is_better:
                best_top1 = validation["top1_accuracy"]
                best_validation_loss = validation["loss"]
                torch.save(checkpoint_contents(
                    model, optimizer, epoch + 1, args, validation
                ), os.path.join(args.output_dir, "discriminator_best.pth"))
            if (epoch + 1) % 10 == 0:
                torch.save(checkpoint_contents(
                    model, optimizer, epoch + 1, args, validation
                ), os.path.join(args.output_dir, "discriminator_epoch%d.pth" % (epoch + 1)))

        torch.save(checkpoint_contents(
            model, optimizer, args.epochs, args, validation
        ), os.path.join(args.output_dir, "discriminator_final.pth"))
    print("Best validation Top-1: %.6f" % best_top1)


def main():
    parser = ArgumentParser(description="Train the paper's distance-aware success scorer")
    parser.add_argument("--eval_dir", required=True)
    parser.add_argument("--feature_dir", required=True)
    parser.add_argument("--split_file", required=True)
    parser.add_argument("--output_dir", default="../models/discriminator_ckpts")
    parser.add_argument("--feature_prefix", default="features_dinov3_base_clip_")
    parser.add_argument("--displacement_threshold", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--rank_weight", type=float, default=1.0)
    parser.add_argument("--contrastive_weight", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train_discriminator(args)


if __name__ == "__main__":
    main()
