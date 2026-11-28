from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import torch

try:
    from .category_encoding import category_to_clip_embedding
    from .distance_discriminator import load_distance_discriminator
    from .feature_extractor import DINOv3BaseFeatureExtractor
except ImportError:
    from category_encoding import category_to_clip_embedding
    from distance_discriminator import load_distance_discriminator
    from feature_extractor import DINOv3BaseFeatureExtractor


@dataclass
class TrackerUpdate:
    distance: float
    score: float
    best_distance: float
    best_score: float
    should_stop: bool
    reason: str


class BestObservationTracker:
    def __init__(self, tau: float = 0.8, d_min: float = 0.15):
        if not 0.0 <= tau <= 1.0:
            raise ValueError("tau must be in [0, 1]")
        if d_min < 0:
            raise ValueError("d_min must be non-negative")
        self.tau = tau
        self.d_min = d_min
        self.best_score = float("-inf")
        self.best_distance = None
        self.best_payload = None
        self.views = 0

    def update(self, distance: float, score: float, payload: Any) -> TrackerUpdate:
        self.views += 1
        if score > self.best_score:
            self.best_score = float(score)
            self.best_distance = float(distance)
            self.best_payload = payload
        if self.best_score >= self.tau:
            should_stop, reason = True, "score_threshold"
        elif distance <= self.d_min:
            should_stop, reason = True, "minimum_distance"
        else:
            should_stop, reason = False, "continue"
        return TrackerUpdate(
            float(distance), float(score), self.best_distance, self.best_score,
            should_stop, reason,
        )


class DistanceAwareViewSelector:
    def __init__(self, discriminator_path: str, category: str,
                 distance_range: Tuple[float, float], tau: float = 0.8,
                 d_min: float = 0.15, device: str = "cuda",
                 model_name: str = "vit_base_patch16_dinov3.lvd1689m",
                 clip_pretrained: str = "laion2b_s34b_b79k"):
        self.device = torch.device(device)
        self.category = category
        self.feature_extractor = DINOv3BaseFeatureExtractor(
            device=device, model_name=model_name, distance_range=distance_range,
        )
        self.discriminator, self.checkpoint = load_distance_discriminator(
            discriminator_path, self.device
        )
        self.category_embedding = category_to_clip_embedding(
            category, device=device, pretrained=clip_pretrained
        )
        self.tracker = BestObservationTracker(tau=tau, d_min=d_min)

    def reset(self) -> None:
        self.tracker = BestObservationTracker(
            tau=self.tracker.tau, d_min=self.tracker.d_min
        )

    def score_features(self, features: np.ndarray) -> float:
        tensor = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if tensor.shape != (1035,):
            raise ValueError("Expected a 1035D feature, got %s" % (tensor.shape,))
        with torch.no_grad():
            return float(self.discriminator(tensor.unsqueeze(0)).item())

    def update(self, rgb: np.ndarray, depth: np.ndarray, distance: float,
               observation: Optional[Any] = None) -> TrackerUpdate:
        visual_depth_distance = self.feature_extractor.extract(rgb, depth, distance)
        features = np.concatenate([visual_depth_distance, self.category_embedding])
        score = self.score_features(features)
        if observation is None:
            observation = {
                "rgb": np.array(rgb, copy=True),
                "depth": np.array(depth, copy=True),
                "distance": float(distance),
                "features": features,
            }
        return self.tracker.update(distance, score, observation)

    @property
    def best_observation(self):
        return self.tracker.best_payload
