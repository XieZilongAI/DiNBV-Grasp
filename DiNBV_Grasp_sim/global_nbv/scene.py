import itertools
import os
from typing import Iterable, List, Sequence

import numpy as np
from PIL import Image

from .mesh_renderer import MeshRenderer, grid_mesh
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
                 voxel_shape=(100, 100, 60), voxel_size=0.02,
                 render_splat_radius=1):
        if not 0 <= render_splat_radius <= 3:
            raise ValueError("render_splat_radius must be between 0 and 3")
        self.render_splat_radius = int(render_splat_radius)
        self.voxels = VoxelGrid(voxel_origin, voxel_shape, voxel_size)
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.float32)

    def observation_points(self, observation: RGBDObservation):
        depth = observation.depth
        rows, columns = np.where(np.isfinite(depth) & (depth > 0))
        if not len(rows):
            empty = np.empty((0, 3), dtype=np.float32)
            return empty, empty.copy()
        values = depth[rows, columns]
        x = (columns - observation.intrinsics[0, 2]) / observation.intrinsics[0, 0] * values
        y = (rows - observation.intrinsics[1, 2]) / observation.intrinsics[1, 1] * values
        camera_points = np.stack([x, y, values, np.ones_like(values)], axis=1)
        world_points = (observation.camera_to_world @ camera_points.T).T[:, :3]
        colors = _colors(observation.rgb)[rows, columns]
        return world_points.astype(np.float32), colors.astype(np.float32)

    def update(self, observation: RGBDObservation, **kwargs):
        points, colors = self.observation_points(observation)
        self.points = np.concatenate([self.points, points])
        self.colors = np.concatenate([self.colors, colors])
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
        rows, columns, colors = rows[order], columns[order], colors[order]
        radius = self.render_splat_radius
        for row_offset in range(-radius, radius + 1):
            for column_offset in range(-radius, radius + 1):
                shifted_rows = rows + row_offset
                shifted_columns = columns + column_offset
                valid = (
                    (shifted_rows >= 0) & (shifted_rows < height)
                    & (shifted_columns >= 0) & (shifted_columns < width)
                )
                image[shifted_rows[valid], shifted_columns[valid]] = colors[valid]
        return image


class VGGTReconstructor:
    def __init__(self, checkpoint="facebook/VGGT-1B", device="cuda"):
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from vggt.models.vggt import VGGT
            from vggt.utils.load_fn import load_and_preprocess_images
        except ImportError as error:
            raise RuntimeError(
                "VGGT is required for scene reconstruction. "
                "Install facebookresearch/vggt and its model checkpoint."
            ) from error
        self.torch = torch
        self.device = str(device)
        checkpoint_path = (
            checkpoint if os.path.isfile(checkpoint)
            else hf_hub_download(repo_id=checkpoint, filename="model.pt")
        )
        self.model = VGGT()
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval()
        self.load_images = load_and_preprocess_images

    def reconstruct(self, image_paths: Sequence[str]):
        images = self.load_images(list(image_paths)).to(self.device)
        with self.torch.inference_mode():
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
    def __init__(self, reconstructor, fuse_metric_depth=True,
                 render_backend="mesh", mesh_edge_scale=5.0, **kwargs):
        super().__init__(**kwargs)
        if render_backend not in ("mesh", "points"):
            raise ValueError("Unknown scene render backend: %s" % render_backend)
        self.reconstructor = reconstructor
        self.fuse_metric_depth = fuse_metric_depth
        self.render_backend = render_backend
        self.mesh_edge_scale = float(mesh_edge_scale)
        self.mesh_renderer = MeshRenderer() if render_backend == "mesh" else None
        self.mesh_panels = []
        self._measured_keys = np.empty(0, dtype=np.int64)
        self.observed_point_count = 0
        self.completion_point_count = 0
        self.observations: List[RGBDObservation] = []
        self.image_paths = []

    def update(self, observation: RGBDObservation, image_path=None, **kwargs):
        if image_path is None:
            raise ValueError("VGGT scene updates require the acquired RGB image path")
        self.observations.append(observation)
        self.image_paths.append(image_path)
        predictions, images = self.reconstructor.reconstruct(self.image_paths)
        predictions = self._align_to_robot_world(predictions, images)
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.float32)
        self.integrate_vggt(predictions, images)
        self.voxels.state.fill(UNKNOWN)
        for acquired in self.observations:
            self.voxels.integrate(acquired)
        if self.fuse_metric_depth:
            self._fuse_observed_depth()
        if self.render_backend == "mesh":
            self._build_mesh_panels(predictions, images)

    def render(self, view: CameraView):
        if self.render_backend == "mesh":
            return self.mesh_renderer.render(self.mesh_panels, view)
        return super().render(view)

    def close(self):
        if self.mesh_renderer is not None:
            self.mesh_renderer.close()

    def _fuse_observed_depth(self):
        predicted_points = self.points
        predicted_colors = self.colors
        measured = [self.observation_points(item) for item in self.observations]
        measured_points = np.concatenate([item[0] for item in measured])
        measured_colors = np.concatenate([item[1] for item in measured])
        measured_indices = self.voxels.indices(measured_points)
        measured_indices = measured_indices[self.voxels.inside(measured_indices)]
        predicted_indices = self.voxels.indices(predicted_points)
        workspace = self.voxels.inside(predicted_indices)

        def keys(indices):
            shape = self.voxels.shape
            return (indices[:, 0] * shape[1] + indices[:, 1]) * shape[2] + indices[:, 2]

        measured_keys = np.unique(keys(measured_indices))
        self._measured_keys = measured_keys
        known_free = np.zeros(len(predicted_points), dtype=bool)
        known_free[workspace] = (
            self.voxels.state[tuple(predicted_indices[workspace].T)] == FREE
        )
        keep = workspace & ~known_free & ~np.isin(keys(predicted_indices), measured_keys)
        self.points = np.concatenate([measured_points, predicted_points[keep]])
        self.colors = np.concatenate([measured_colors, predicted_colors[keep]])
        self.observed_point_count = len(measured_points)
        self.completion_point_count = int(keep.sum())

    def _observation_mesh(self, observation):
        depth = np.asarray(observation.depth, dtype=np.float32)
        rows, columns = np.indices(depth.shape)
        x = (columns - observation.intrinsics[0, 2]) / observation.intrinsics[0, 0] * depth
        y = (rows - observation.intrinsics[1, 2]) / observation.intrinsics[1, 1] * depth
        camera_points = np.stack([x, y, depth, np.ones_like(depth)], axis=-1)
        points = (observation.camera_to_world @ camera_points.reshape(-1, 4).T).T[:, :3]
        points = points.reshape(depth.shape + (3,))
        valid = np.isfinite(depth) & (depth > 0)
        return grid_mesh(
            points, _colors(observation.rgb), valid, self.mesh_edge_scale
        )

    def _completion_faces(self, panel):
        faces = panel["faces"]
        if not len(faces):
            return faces
        centers = panel["vertices"][faces].mean(axis=1)
        indices = self.voxels.indices(centers)
        workspace = self.voxels.inside(indices)
        if not workspace.any():
            return np.empty((0, 3), dtype=np.int32)
        shape = self.voxels.shape
        keys = (indices[:, 0] * shape[1] + indices[:, 1]) * shape[2] + indices[:, 2]
        known_free = np.zeros(len(faces), dtype=bool)
        known_free[workspace] = self.voxels.state[tuple(indices[workspace].T)] == FREE
        keep = workspace & ~known_free
        if self.fuse_metric_depth:
            keep &= ~np.isin(keys, self._measured_keys)
        return faces[keep]

    def _build_mesh_panels(self, predictions, images):
        panels = []
        if self.fuse_metric_depth:
            panels.extend(self._observation_mesh(item) for item in self.observations)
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
        for index in range(points.shape[0]):
            valid = np.isfinite(points[index]).all(axis=-1)
            valid &= confidence[index].squeeze() >= 0.2
            panel = grid_mesh(
                points[index], _colors(images[index]), valid, self.mesh_edge_scale
            )
            panel["faces"] = self._completion_faces(panel)
            panels.append(panel)
        self.mesh_panels = panels

    def _align_to_robot_world(self, predictions, images):
        if "pose_enc" not in predictions:
            raise RuntimeError("VGGT pose_enc is required for robot-world alignment")
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        extrinsics, _ = pose_encoding_to_extri_intri(
            predictions["pose_enc"], images.shape[-2:]
        )
        first_extrinsic = _numpy(extrinsics)[0, 0]
        if first_extrinsic.shape != (3, 4):
            raise RuntimeError("Expected the first VGGT extrinsic to have shape [3, 4]")
        extrinsic_4x4 = np.eye(4)
        extrinsic_4x4[:3, :] = first_extrinsic
        alignment = self.observations[0].camera_to_world @ extrinsic_4x4
        points = _numpy(predictions["world_points"])
        if points.ndim != 5 or points.shape[0] != 1:
            raise RuntimeError("Expected VGGT world_points [1, views, H, W, 3]")
        homogeneous = np.concatenate([
            points, np.ones(points.shape[:-1] + (1,), dtype=points.dtype)
        ], axis=-1)
        aligned = (alignment @ homogeneous.reshape(-1, 4).T).T[:, :3]
        predictions = dict(predictions)
        predictions["world_points"] = aligned.reshape(points.shape).astype(np.float32)
        self.alignment = alignment
        return predictions
