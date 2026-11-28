import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


RESULT_PATTERN = re.compile(r"dist_(\d+(?:\.\d+)?)_result\.json$")
SPLIT_NAMES = ("train", "validation", "test_seen", "test_unseen")


def sample_metadata(sample_name: str) -> Dict[str, str]:
    parts = sample_name.split("_")
    if len(parts) != 5:
        raise ValueError("Invalid sample name: %s" % sample_name)
    return {
        "instance": parts[0],
        "category": parts[1],
        "scene": parts[2],
        "action": parts[3],
        "trajectory": parts[4],
    }


def discover_distance_results(sample_dir: str) -> Dict[float, str]:
    results = {}
    if not os.path.isdir(sample_dir):
        return results
    for filename in os.listdir(sample_dir):
        match = RESULT_PATTERN.match(filename)
        if match:
            results[float(match.group(1))] = os.path.join(sample_dir, filename)
    return results


def manipulation_success(result: Dict, displacement_threshold: float = 0.1) -> bool:
    start = result.get("start_target_part_qpos")
    end = result.get("final_target_part_qpos")
    if start is None or end is None:
        raise ValueError("Paper labels require start_target_part_qpos and final_target_part_qpos")
    if not result.get("succ", True):
        return False
    return bool(abs(float(end) - float(start)) > displacement_threshold)


def load_success_label(result_path: str, displacement_threshold: float = 0.1) -> bool:
    with open(result_path, "r") as handle:
        result = json.load(handle)
    return manipulation_success(result, displacement_threshold)


def feature_path(feature_dir: str, sample_name: str, prefix: str, distance: float) -> str:
    return os.path.join(
        feature_dir, sample_name, "%sdist%.1f.npy" % (prefix, distance)
    )


def list_eval_samples(eval_dir: str, data_dir: Optional[str] = None) -> List[str]:
    samples = []
    for name in os.listdir(eval_dir):
        if not os.path.isdir(os.path.join(eval_dir, name)):
            continue
        try:
            sample_metadata(name)
        except ValueError:
            continue
        if not discover_distance_results(os.path.join(eval_dir, name)):
            continue
        if data_dir is not None and not os.path.isdir(os.path.join(data_dir, name)):
            continue
        samples.append(name)
    return sorted(samples)


def _partition_instances(instances: Sequence[str], rng: np.random.RandomState):
    instances = list(instances)
    rng.shuffle(instances)
    count = len(instances)
    train_count = int(count * 0.70)
    validation_count = int(count * 0.15)
    if count >= 3:
        train_count = max(1, train_count)
        validation_count = max(1, validation_count)
        train_count = min(train_count, count - validation_count - 1)
    validation_end = train_count + validation_count
    return (
        set(instances[:train_count]),
        set(instances[train_count:validation_end]),
        set(instances[validation_end:]),
    )


def create_split_manifest(sample_names: Iterable[str], seed: int = 42,
                          categories: Optional[Sequence[str]] = None) -> Dict:
    metadata = {name: sample_metadata(name) for name in sorted(set(sample_names))}
    counts = {}
    for item in metadata.values():
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    if categories is None:
        categories = sorted(counts, key=lambda cat: (-counts[cat], cat))[:20]
    categories = list(dict.fromkeys(categories))
    if len(categories) != 20:
        raise ValueError("Exactly 20 categories are required; got %d" % len(categories))
    missing = sorted(set(categories) - set(counts))
    if missing:
        raise ValueError("Categories without samples: %s" % ", ".join(missing))

    rng = np.random.RandomState(seed)
    shuffled_categories = list(categories)
    rng.shuffle(shuffled_categories)
    train_categories = sorted(shuffled_categories[:12])
    validation_categories = sorted(shuffled_categories[12:16])
    test_categories = sorted(shuffled_categories[16:])

    instance_keys = sorted({
        "%s:%s" % (item["category"], item["instance"])
        for item in metadata.values() if item["category"] in train_categories
    })
    train_instances, validation_instances, test_instances = _partition_instances(
        instance_keys, rng
    )
    splits = {name: [] for name in SPLIT_NAMES}
    instance_assignments = {}
    for sample_name, item in metadata.items():
        category = item["category"]
        if category not in categories:
            continue
        instance_key = "%s:%s" % (category, item["instance"])
        if category in test_categories:
            split = "test_unseen"
        elif category in validation_categories:
            split = "validation"
        elif instance_key in train_instances:
            split = "train"
        elif instance_key in validation_instances:
            split = "validation"
        elif instance_key in test_instances:
            split = "test_seen"
        else:
            continue
        splits[split].append(sample_name)
        previous = instance_assignments.setdefault(instance_key, split)
        if previous != split:
            raise RuntimeError("Object instance appears in multiple splits: %s" % instance_key)

    return {
        "version": 1,
        "seed": seed,
        "displacement_threshold": 0.1,
        "category_split": {"train": 12, "validation": 4, "test": 4},
        "instance_split": {"train": 0.70, "validation": 0.15, "test_seen": 0.15},
        "categories": {
            "train": train_categories,
            "validation": validation_categories,
            "test": test_categories,
        },
        "splits": {name: sorted(samples) for name, samples in splits.items()},
        "instance_assignments": instance_assignments,
    }


def save_split_manifest(manifest: Dict, output_path: str) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)


def load_split_manifest(path: str) -> Dict:
    with open(path, "r") as handle:
        manifest = json.load(handle)
    splits = manifest["splits"]
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError("Split file must contain %s" % (SPLIT_NAMES,))
    owners = {}
    for split_name, sample_names in splits.items():
        for sample_name in sample_names:
            if sample_name in owners:
                raise ValueError("Sample appears in two splits: %s" % sample_name)
            owners[sample_name] = split_name
            metadata = sample_metadata(sample_name)
            instance_key = "%s:%s" % (metadata["category"], metadata["instance"])
            assigned = manifest["instance_assignments"].get(instance_key)
            if assigned is not None and assigned != split_name:
                raise ValueError("Object instance crosses splits: %s" % instance_key)
    return manifest
