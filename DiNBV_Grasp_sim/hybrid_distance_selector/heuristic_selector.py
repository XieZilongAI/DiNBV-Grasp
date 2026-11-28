from collections import defaultdict

import numpy as np

try:
    from .evaluation import sample_metadata
except ImportError:
    from evaluation import sample_metadata


class HeuristicDistanceSelector:
    def __init__(self, training_dataset):
        by_category = defaultdict(list)
        global_distances = []
        for sample in training_dataset.samples:
            if sample["success"]:
                category = sample_metadata(sample["sample_name"])["category"]
                by_category[category].append(sample["distance"])
                global_distances.append(sample["distance"])
        self.global_center, self.global_tolerance = self._statistics(global_distances)
        self.category_priors = {
            category: self._statistics(distances)
            for category, distances in by_category.items()
        }

    @staticmethod
    def _statistics(distances):
        if not distances:
            return 3.5, 0.8
        return float(np.mean(distances)), max(float(np.std(distances)), 0.1)

    def score(self, features, distance, category):
        center, tolerance = self.category_priors.get(
            category, (self.global_center, self.global_tolerance)
        )
        distance_score = np.exp(-0.5 * ((distance - center) / tolerance) ** 2)
        depth_mean = max(abs(float(features[512])), 1e-6)
        depth_std = abs(float(features[513]))
        depth_min = float(features[514])
        depth_max = float(features[515])
        valid_ratio = float(np.clip(features[520], 0.0, 1.0))
        consistency = 1.0 / (1.0 + depth_std / depth_mean)
        relative_range = max(0.0, depth_max - depth_min) / depth_mean
        range_score = np.exp(-relative_range)
        depth_quality = 0.5 * valid_ratio + 0.3 * consistency + 0.2 * range_score
        return float(0.6 * depth_quality + 0.4 * distance_score)
