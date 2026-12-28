import json
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from hybrid_distance_selector.atomic_io import fsync_path
from .scene import VoxelGrid
from .types import CameraView, RGBDObservation


def view_to_dict(view):
    return {
        "name": view.name,
        "camera_to_world": np.asarray(view.camera_to_world).tolist(),
        "intrinsics": np.asarray(view.intrinsics).tolist(),
        "image_size": list(view.image_size),
        "ik_valid": view.ik_valid,
        "collision_free": view.collision_free,
        "safe": view.safe,
        "motion_cost": view.motion_cost,
    }


def view_from_dict(record):
    return CameraView(
        record["name"], record["camera_to_world"], record["intrinsics"],
        tuple(record["image_size"]), record["ik_valid"], record["collision_free"],
        record["safe"], record["motion_cost"],
    )


def save_array(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.%d.npy" % time.time_ns())
    np.save(temporary, value)
    os.replace(temporary, path)
    fsync_path(path)


def save_observation(observation, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(observation.metadata)
    raw_depth = np.asarray(metadata.pop("raw_depth", observation.depth))
    temporary = path.with_name(path.stem + ".tmp.%d" % time.time_ns())
    with temporary.open("wb") as handle:
        np.savez(
            handle, rgb=observation.rgb, depth=observation.depth,
            camera_to_world=observation.camera_to_world,
            intrinsics=observation.intrinsics, raw_depth=raw_depth,
            near=float(metadata.get("near", 0.1)), far=float(metadata.get("far", 100.0)),
            metadata_json=json.dumps(metadata),
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    fsync_path(path)


def load_observation(path):
    with np.load(path) as data:
        metadata = json.loads(str(data["metadata_json"]))
        metadata["raw_depth"] = data["raw_depth"]
        metadata["near"] = float(data["near"])
        metadata["far"] = float(data["far"])
        return RGBDObservation(
            data["rgb"], data["depth"], data["camera_to_world"],
            data["intrinsics"], metadata,
        )


class ProcessService:
    def __init__(self, python, arguments, device, log_path, timeout=900, environment=None):
        environment = os.environ.copy() if environment is None else environment.copy()
        root = str(Path(__file__).resolve().parents[1])
        environment["PYTHONPATH"] = root + os.pathsep + environment.get("PYTHONPATH", "")
        environment["CUDA_VISIBLE_DEVICES"] = str(device)
        environment["HF_HUB_OFFLINE"] = "1"
        environment.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        environment["OMP_NUM_THREADS"] = "2"
        environment["PYTHONUNBUFFERED"] = "1"
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("x")
        self.timeout = float(timeout)
        self.process = subprocess.Popen(
            [str(python), "-u", "-m", "global_nbv.simulation_worker"] + list(arguments),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, bufsize=1, env=environment,
        )
        self.closed = False

    def call(self, action, **payload):
        if self.closed:
            raise RuntimeError("Service is closed")
        if self.process.poll() is not None:
            raise RuntimeError("Service exited with %d; see %s" % (self.process.returncode, self.log_path))
        self.process.stdin.write(json.dumps({"action": action, **payload}) + "\n")
        self.process.stdin.flush()
        selector = selectors.DefaultSelector()
        selector.register(self.process.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + self.timeout
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("Service timeout: %s; see %s" % (action, self.log_path))
                line = self.process.stdout.readline()
                if not line:
                    raise RuntimeError("Service closed without a response; see %s" % self.log_path)
                try:
                    response = json.loads(line)
                    break
                except json.JSONDecodeError:
                    self.log.write("[service stdout] " + line)
                    self.log.flush()
        finally:
            selector.close()
        if not response.get("ok"):
            raise RuntimeError("Service %s failed: %s; see %s" % (action, response.get("error"), self.log_path))
        return response

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.poll() is None:
                self.process.stdin.close()
                self.process.wait(timeout=30)
        finally:
            self.log.close()
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait(timeout=30)


class RemoteScene:
    def __init__(self, service, work_dir):
        self.service = service
        self.work_dir = Path(work_dir)
        self.voxels = VoxelGrid((-1.0, -1.0, -0.1), (100, 100, 60))
        self.updates = 0

    def metadata(self):
        return self.service.call("metadata")

    def initialize(self, view):
        return self.service.call("initialize", view=view_to_dict(view))

    def update(self, observation, image_path=None, **kwargs):
        if image_path is None:
            image_path = observation.metadata.get("image_path")
        path = self.work_dir / "observations" / ("input_%04d.npz" % self.updates)
        save_observation(observation, path)
        response = self.service.call(
            "update", observation=str(path), image_path=str(image_path),
            state=str(self.work_dir / "voxels" / ("state_%04d.npy" % self.updates)),
        )
        self.voxels = VoxelGrid(response["origin"], response["shape"], response["voxel_size"])
        self.voxels.state = np.load(response["state"])
        self.updates += 1
        return response

    def render(self, view):
        if Path(view.name).name != view.name:
            raise ValueError("Invalid candidate view name")
        path = self.work_dir / "renders" / ("render_%04d_%s.png" % (self.updates, view.name))
        response = self.service.call("render", view=view_to_dict(view), output=str(path))
        with Image.open(response["image"]) as image:
            return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0

    def validate(self, views, current_qpos):
        response = self.service.call(
            "validate", views=[view_to_dict(view) for view in views],
            current_qpos=np.asarray(current_qpos).tolist(),
        )
        validated = [view_from_dict(record) for record in response["views"]]
        targets = {name: np.asarray(value) for name, value in response["targets"].items()}
        return validated, targets

    def mark_moved(self, view, qpos):
        self.service.call("mark_moved", view=view_to_dict(view), qpos=np.asarray(qpos).tolist())

    def close(self):
        self.service.close()


class RemoteSegmenter:
    def __init__(self, service, work_dir):
        self.service = service
        self.work_dir = Path(work_dir)
        self.calls = 0

    def segment(self, rgb, target_instruction):
        index = self.calls
        self.calls += 1
        image_path = self.work_dir / "visibility_inputs" / ("input_%04d.png" % index)
        mask_path = self.work_dir / "masks" / ("mask_%04d.npy" % index)
        image_path.parent.mkdir(parents=True, exist_ok=True)
        array = np.asarray(rgb)
        if array.dtype != np.uint8:
            array = array.astype(np.float32)
            if array.size and np.nanmax(array) <= 1.0:
                array *= 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        Image.fromarray(array).convert("RGB").save(image_path)
        response = self.service.call(
            "segment", image=str(image_path), prompt=target_instruction,
            output=str(mask_path),
        )
        if not response["detected"]:
            return None
        mask = np.load(response["mask"])
        if mask.shape != rgb.shape[:2]:
            raise RuntimeError("Remote SAM3 returned an invalid mask shape")
        return mask if mask.any() else None

    def close(self):
        self.service.close()


def start_renderer(python, device, work_dir, vggt_checkpoint, robot_urdf,
                   object_urdf, object_scale, object_qpos, camera_to_hand):
    work_dir = Path(work_dir)
    environment = os.environ.copy()
    environment["PYOPENGL_PLATFORM"] = "egl"
    environment["EGL_DEVICE_ID"] = str(device)
    environment["LIBGL_ALWAYS_SOFTWARE"] = "0"
    arguments = [
        "renderer", "--work_dir", str(work_dir),
        "--vggt_checkpoint", str(vggt_checkpoint), "--robot_urdf", str(robot_urdf),
        "--object_urdf", str(object_urdf), "--object_scale", str(object_scale),
        "--object_qpos", json.dumps(list(object_qpos)),
        "--camera_to_hand", json.dumps(np.asarray(camera_to_hand).tolist()),
    ]
    service = ProcessService(
        python, arguments, device, work_dir / "renderer_stderr.log",
        environment=environment,
    )
    return RemoteScene(service, work_dir)


def start_segmenter(python, device, work_dir, sam3_checkpoint):
    work_dir = Path(work_dir)
    arguments = ["segmenter", "--work_dir", str(work_dir), "--sam3_checkpoint", str(sam3_checkpoint)]
    service = ProcessService(python, arguments, device, work_dir / "segmenter_stderr.log")
    return RemoteSegmenter(service, work_dir)
