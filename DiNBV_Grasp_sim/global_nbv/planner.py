from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .types import CameraView


@dataclass
class ScoredCandidate:
    view: CameraView
    geometric: float
    semantic: float
    execution: float
    total: float


def normalize(values: Sequence[float]):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return values
    minimum, maximum = float(values.min()), float(values.max())
    if np.isclose(maximum, minimum):
        return np.zeros_like(values)
    return (values - minimum) / (maximum - minimum)


class GlobalNBVPlanner:
    def __init__(self, scene, semantic_student=None, max_steps=5,
                 visibility_threshold=0.75, motion_penalty=1.0,
                 low_visibility_weights=(0.70, 0.15, 0.15),
                 visible_weights=(0.25, 0.50, 0.25)):
        self.scene = scene
        self.semantic_student = semantic_student
        self.max_steps = max_steps
        self.visibility_threshold = visibility_threshold
        self.motion_penalty = motion_penalty
        self.low_visibility_weights = low_visibility_weights
        self.visible_weights = visible_weights
        for weights in (low_visibility_weights, visible_weights):
            if len(weights) != 3 or not np.isclose(sum(weights), 1.0):
                raise ValueError("Each (alpha, beta, gamma) weight tuple must sum to one")

    def weights(self, visibility):
        if visibility < 0.2:
            return self.low_visibility_weights
        return self.visible_weights

    def should_continue(self, exploration_step, visibility):
        return exploration_step < self.max_steps and visibility < self.visibility_threshold

    def select_next_best_view(self, views: Sequence[CameraView], visibility: float,
                              target_detected: bool, target_instruction: str):
        feasible = [view for view in views if view.feasible]
        if not feasible:
            return None, []
        geometric_counts = np.array([
            self.scene.voxels.geometric_gain(view) for view in feasible
        ], dtype=np.float64)
        rendered = [self.scene.render(view) for view in feasible]
        if target_detected:
            if self.semantic_student is None:
                raise RuntimeError("A distilled semantic student is required after target detection")
            semantic = np.asarray(self.semantic_student.score_batch(
                rendered, target_instruction
            ))
        else:
            semantic = np.zeros(len(feasible), dtype=np.float64)
        motion_cost = normalize([view.motion_cost for view in feasible])
        execution = np.exp(-self.motion_penalty * motion_cost)
        geometric_scores = normalize(geometric_counts)
        semantic_scores = normalize(semantic)
        execution_scores = normalize(execution)
        alpha, beta, gamma = self.weights(visibility)
        candidates = []
        for index, view in enumerate(feasible):
            total = (
                alpha * geometric_scores[index]
                + beta * semantic_scores[index]
                + gamma * execution_scores[index]
            )
            candidates.append(ScoredCandidate(
                view, float(geometric_scores[index]), float(semantic_scores[index]),
                float(execution_scores[index]), float(total),
            ))
        candidates.sort(key=lambda candidate: candidate.total, reverse=True)
        return candidates[0].view, candidates
