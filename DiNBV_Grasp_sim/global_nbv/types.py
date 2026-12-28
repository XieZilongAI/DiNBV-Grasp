from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np


SAPIEN_FROM_OPENCV = np.array([
    [0.0, 0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])


def sapien_camera_to_world(camera_to_world):
    camera_to_world = np.asarray(camera_to_world, dtype=np.float64)
    if camera_to_world.shape != (4, 4):
        raise ValueError("camera_to_world must be 4x4")
    return camera_to_world @ SAPIEN_FROM_OPENCV


@dataclass
class CameraView:
    """Candidate pose in OpenCV convention: x-right, y-down, z-forward."""

    name: str
    camera_to_world: np.ndarray
    intrinsics: np.ndarray
    image_size: Tuple[int, int] = (336, 336)
    ik_valid: bool = True
    collision_free: bool = True
    safe: bool = True
    motion_cost: float = 0.0

    def __post_init__(self):
        self.camera_to_world = np.asarray(self.camera_to_world, dtype=np.float64)
        self.intrinsics = np.asarray(self.intrinsics, dtype=np.float64)
        if self.camera_to_world.shape != (4, 4):
            raise ValueError("camera_to_world must be 4x4")
        if self.intrinsics.shape != (3, 3):
            raise ValueError("intrinsics must be 3x3")

    @property
    def world_to_camera(self):
        return np.linalg.inv(self.camera_to_world)

    @property
    def feasible(self):
        return self.ik_valid and self.collision_free and self.safe


@dataclass
class RGBDObservation:
    """RGB-D observation with an OpenCV-convention camera_to_world matrix."""

    rgb: np.ndarray
    depth: np.ndarray
    camera_to_world: np.ndarray
    intrinsics: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.rgb = np.asarray(self.rgb)
        self.depth = np.asarray(self.depth, dtype=np.float32)
        self.camera_to_world = np.asarray(self.camera_to_world, dtype=np.float64)
        self.intrinsics = np.asarray(self.intrinsics, dtype=np.float64)
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError("rgb must have shape [H, W, 3]")
        if self.depth.shape != self.rgb.shape[:2]:
            raise ValueError("depth and RGB shapes differ")
        if self.camera_to_world.shape != (4, 4) or self.intrinsics.shape != (3, 3):
            raise ValueError("Invalid camera matrices")

    def camera_view(self, name="observation"):
        return CameraView(
            name=name,
            camera_to_world=self.camera_to_world,
            intrinsics=self.intrinsics,
            image_size=(self.rgb.shape[0], self.rgb.shape[1]),
        )


@dataclass
class PipelineResult:
    status: str
    reason: str
    stage1_observations: int
    stage2_observations: int
    grasp: Any = None
    history: list = field(default_factory=list)
    execution: Any = None
