import itertools
from typing import Iterable, List, Sequence

import numpy as np
from PIL import Image

from .types import CameraView, RGBDObservation


UNKNOWN = 0
FREE = 1
OCCUPIED = 2


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def _colors(rgb):
    rgb = _numpy(rgb)
    if rgb.dtype != np.uint8:
        rgb = rgb.astype(np.float32)
        if rgb.size and np.nanmax(rgb) <= 1.0:
            rgb *= 255.0
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb.astype(np.float32) / 255.0


def sample_hemisphere_views(center, radii, azimuths, elevations, intrinsics,
                            image_size=(336, 336)):
    center = np.asarray(center, dtype=np.float64)
    views = []
    for radius, azimuth, elevation in itertools.product(radii, azimuths, elevations):
        position = center + radius * np.array([
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ])
        forward = center - position
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 0.0, 1.0])
        if abs(float(forward @ up)) > 0.99:
            up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        down /= np.linalg.norm(down)
        pose = np.eye(4)
        pose[:3, :3] = np.stack([right, down, forward], axis=1)
        pose[:3, 3] = position
        views.append(CameraView(
            "r%.3f_az%.3f_el%.3f" % (radius, azimuth, elevation),
            pose, np.asarray(intrinsics), image_size,
        ))
    return views


class VoxelGrid:
    def __init__(self, origin, shape, voxel_size=0.02):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.shape = tuple(int(size) for size in shape)
        if len(self.shape) != 3 or min(self.shape) <= 0:
            raise ValueError("Voxel shape must contain three positive dimensions")
        self.voxel_size = float(voxel_size)
        self.state = np.full(self.shape, UNKNOWN, dtype=np.uint8)

    def indices(self, points):
        return np.floor((points - self.origin) / self.voxel_size).astype(np.int64)

    def inside(self, indices):
        return np.all((indices >= 0) & (indices < np.asarray(self.shape)), axis=-1)

    def integrate(self, observation: RGBDObservation, stride=4):
        depth = observation.depth
        camera_origin = observation.camera_to_world[:3, 3]
        for row in range(0, depth.shape[0], stride):
            for column in range(0, depth.shape[1], stride):
                distance = float(depth[row, column])
                if not np.isfinite(distance) or distance <= 0:
                    continue
                point = _unproject_pixel(
                    row, column, distance, observation.intrinsics,
                    observation.camera_to_world,
                )
                vector = point - camera_origin
                length = np.linalg.norm(vector)
                steps = max(2, int(np.ceil(length / (self.voxel_size * 0.5))))
                ray = camera_origin + np.linspace(0.0, 1.0, steps)[:, None] * vector
                indices = self.indices(ray)
                valid = self.inside(indices)
                valid_indices = indices[valid]
                if not len(valid_indices):
                    continue
                for index in valid_indices[:-1]:
                    key = tuple(index)
                    if self.state[key] == UNKNOWN:
                        self.state[key] = FREE
                if valid[-1]:
                    self.state[tuple(valid_indices[-1])] = OCCUPIED

    def geometric_gain(self, view: CameraView, ray_samples=12, max_distance=3.0):
        rows = np.linspace(0, view.image_size[0] - 1, ray_samples).astype(int)
        columns = np.linspace(0, view.image_size[1] - 1, ray_samples).astype(int)
        unknown_voxels = set()
        for row, column in itertools.product(rows, columns):
            fx = view.intrinsics[0, 0]
            fy = view.intrinsics[1, 1]
            cx = view.intrinsics[0, 2]
            cy = view.intrinsics[1, 2]
            direction_camera = np.array([
                (column - cx) / fx, (row - cy) / fy, 1.0
            ])
            direction_camera /= np.linalg.norm(direction_camera)
            direction = view.camera_to_world[:3, :3] @ direction_camera
            start = view.camera_to_world[:3, 3]
            steps = max(2, int(np.ceil(max_distance / (self.voxel_size * 0.5))))
            ray = start + np.linspace(0.0, max_distance, steps)[:, None] * direction
            indices = self.indices(ray)
            for index in indices:
                if not self.inside(index):
                    break
                key = tuple(index)
                value = self.state[key]
                if value == UNKNOWN:
                    unknown_voxels.add(key)
                    break
                if value == OCCUPIED:
                    break
        return len(unknown_voxels)


def _unproject_pixel(row, column, depth, intrinsics, camera_to_world):
    x = (column - intrinsics[0, 2]) / intrinsics[0, 0] * depth
    y = (row - intrinsics[1, 2]) / intrinsics[1, 1] * depth
    point = np.array([x, y, depth, 1.0])
    return (camera_to_world @ point)[:3]


class PointCloudScene:
    def __init__(self, voxel_origin=(-1.0, -1.0, -0.1),
                 voxel_shape=(100, 100, 60), voxel_size=0.02):
        self.voxels = VoxelGrid(voxel_origin, voxel_shape, voxel_size)
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.float32)

    def update(self, observation: RGBDObservation, **kwargs):
        depth = observation.depth
        rows, columns = np.where(np.isfinite(depth) & (depth > 0))
        if len(rows):
            values = depth[rows, columns]
            x = (columns - observation.intrinsics[0, 2]) / observation.intrinsics[0, 0] * values
            y = (rows - observation.intrinsics[1, 2]) / observation.intrinsics[1, 1] * values
            camera_points = np.stack([x, y, values, np.ones_like(values)], axis=1)
            world_points = (observation.camera_to_world @ camera_points.T).T[:, :3]
            colors = _colors(observation.rgb)[rows, columns]
            self.points = np.concatenate([self.points, world_points.astype(np.float32)])
            self.colors = np.concatenate([self.colors, colors.astype(np.float32)])
        self.voxels.integrate(observation)

    def integrate_vggt(self, predictions, images, confidence_threshold=0.2):
        if "world_points" not in predictions:
            raise RuntimeError("VGGT predictions do not contain world_points")
        points = _numpy(predictions["world_points"])
        if points.ndim == 5:
            points = points[0]
        confidence = _numpy(predictions.get(
            "world_points_conf", np.ones(points.shape[:-1])
        ))
        if confidence.ndim == 4:
            confidence = confidence[0]
        images = _numpy(images)
        if images.ndim == 5:
            images = images[0]
        if images.ndim == 4 and images.shape[1] == 3:
            images = images.transpose(0, 2, 3, 1)
        while points.ndim > 4:
            points = points.squeeze(0)
            confidence = confidence.squeeze(0)
        if points.ndim != 4 or points.shape[-1] != 3:
            raise RuntimeError("Expected VGGT world_points [views, H, W, 3]")
        for index in range(points.shape[0]):
            mask = np.isfinite(points[index]).all(axis=-1)
            mask &= confidence[index].squeeze() >= confidence_threshold
            image = _colors(images[index])
            if image.shape[:2] != mask.shape:
                image = np.asarray(Image.fromarray(
                    (image * 255).astype(np.uint8)
                ).resize((mask.shape[1], mask.shape[0]))) / 255.0
            self.points = np.concatenate([self.points, points[index][mask].astype(np.float32)])
            self.colors = np.concatenate([self.colors, image[mask].astype(np.float32)])

    def render(self, view: CameraView):
        height, width = view.image_size
        image = np.ones((height, width, 3), dtype=np.float32)
        if not len(self.points):
            return image
        homogeneous = np.concatenate([
            self.points, np.ones((len(self.points), 1), dtype=np.float32)
        ], axis=1)
        camera_points = (view.world_to_camera @ homogeneous.T).T[:, :3]
        valid = camera_points[:, 2] > 1e-6
        camera_points = camera_points[valid]
        colors = self.colors[valid]
        x = view.intrinsics[0, 0] * camera_points[:, 0] / camera_points[:, 2] + view.intrinsics[0, 2]
        y = view.intrinsics[1, 1] * camera_points[:, 1] / camera_points[:, 2] + view.intrinsics[1, 2]
        columns = np.rint(x).astype(int)
        rows = np.rint(y).astype(int)
        valid = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
        columns, rows = columns[valid], rows[valid]
        depths, colors = camera_points[valid, 2], colors[valid]
        order = np.argsort(depths)[::-1]
        image[rows[order], columns[order]] = colors[order]
        return image


class VGGTReconstructor:
    def __init__(self, checkpoint="facebook/VGGT-1B", device="cuda"):
        try:
            import torch
            from vggt.models.vggt import VGGT
            from vggt.utils.load_fn import load_and_preprocess_images
        except ImportError as error:
            raise RuntimeError(
                "VGGT is required for paper-aligned scene reconstruction. "
                "Install facebookresearch/vggt and its model checkpoint."
            ) from error
        self.torch = torch
        self.device = str(device)
        self.model = VGGT.from_pretrained(checkpoint).to(self.device).eval()
        self.load_images = load_and_preprocess_images

    def reconstruct(self, image_paths: Sequence[str]):
        images = self.load_images(list(image_paths)).to(self.device)
        with self.torch.no_grad():
            if self.device.startswith("cuda"):
                dtype = (self.torch.bfloat16
                         if self.torch.cuda.get_device_capability()[0] >= 8
                         else self.torch.float16)
                with self.torch.cuda.amp.autocast(dtype=dtype):
                    predictions = self.model(images)
            else:
                predictions = self.model(images)
        return predictions, images


class VGGTPointCloudScene(PointCloudScene):
    def __init__(self, reconstructor, **kwargs):
        super().__init__(**kwargs)
        self.reconstructor = reconstructor
        self.observations: List[RGBDObservation] = []
        self.image_paths = []

    def update(self, observation: RGBDObservation, image_path=None, **kwargs):
        if image_path is None:
            raise ValueError("VGGT scene updates require the acquired RGB image path")
        self.observations.append(observation)
        self.image_paths.append(image_path)
        predictions, images = self.reconstructor.reconstruct(self.image_paths)
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.float32)
        self.integrate_vggt(predictions, images)
        self.voxels.state.fill(UNKNOWN)
        for acquired in self.observations:
            self.voxels.integrate(acquired)
