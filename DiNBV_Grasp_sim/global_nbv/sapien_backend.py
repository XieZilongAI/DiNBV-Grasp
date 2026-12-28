import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
import llama
from camera import Camera
from env_ori import Env
from robots.panda_robot import Robot
from sapien.core import Pose

from hybrid_distance_selector.feature_extractor import linearize_sapien_depth
from hybrid_distance_selector.evaluation import manipulation_success, sample_metadata
from prediction_formats import validate_manipllm_prediction
from .pipeline import RobotBackend
from .remote_services import save_array
from .render_teacher_views import teacher_candidate_views
from .types import SAPIEN_FROM_OPENCV, CameraView, RGBDObservation, sapien_camera_to_world


DEFAULT_CAMERA_TO_HAND = np.diag([-1.0, -1.0, 1.0, 1.0])
HOME_QPOS = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785, 0.04, 0.04])


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Cannot normalize a zero or non-finite vector")
    return vector / norm


def rotation_error(first, second):
    relative = np.asarray(first)[:3, :3] @ np.asarray(second)[:3, :3].T
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cosine))


def load_simulation(data_dir, record_name, asset_dir, log_path=None):
    metadata = sample_metadata(record_name)
    source = Path(data_dir) / record_name
    replay = json.loads((source / "result.json").read_text())
    seed = int(replay.get("random_seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    log = Path(log_path).open("x") if log_path is not None else None
    env = None
    try:
        env = Env(flog=log, show_gui=False)
        camera_metadata = replay["camera_metadata"]
        camera = Camera(
            env, theta=float(camera_metadata["theta"]),
            phi=float(camera_metadata["phi"]), dist=float(camera_metadata["dist"]),
        )
        object_urdf = Path(asset_dir) / metadata["instance"] / "mobility.urdf"
        material = env.get_material(4, 4, 0.01)
        env.load_object(replay["scale"], str(object_urdf), material, state=replay["object_state"])
        env.set_object_joint_angles(replay["joint_angles"])
        current = env.get_object_qpos()
        still = 0
        steps = 0
        while still < 5000 and steps < 20000:
            env.step()
            env.render()
            updated = env.get_object_qpos()
            invalid_contact = any(
                abs(point.impulse @ point.impulse) > 1e-4
                for contact in env.scene.get_contacts() for point in contact.points
            )
            if np.max(np.abs(updated - current)) < 1e-6 and not invalid_contact:
                still += 1
            else:
                still = 0
            current = updated
            steps += 1
        if still < 5000:
            raise RuntimeError("Object did not settle: %s" % record_name)
        return replay, env, camera, log
    except Exception:
        if env is not None:
            env.close()
        if log is not None:
            log.close()
        raise


def capture_reference(data_dir, record_name, asset_dir, output_dir):
    output = Path(output_dir) / record_name
    output.mkdir(parents=True, exist_ok=False)
    replay, env, camera, log = load_simulation(
        data_dir, record_name, asset_dir, output / "simulation.log"
    )
    try:
        rgb, raw_depth = camera.get_observation()
        metadata = camera.get_metadata_json()
        image_path = output / "rgb.png"
        Image.fromarray((rgb * 255).astype(np.uint8)).save(image_path)
        save_array(raw_depth, output / "raw_depth.npy")
        observation = RGBDObservation(
            rgb, linearize_sapien_depth(raw_depth, metadata["near"], metadata["far"]),
            sapien_camera_to_world(metadata["mat44"]),
            np.asarray(metadata["camera_matrix"])[:3, :3],
            {"raw_depth": raw_depth, "near": metadata["near"], "far": metadata["far"],
             "distance": metadata["dist"], "image_path": str(image_path),
             "calibration_record": record_name},
        )
        return observation, replay
    finally:
        env.close()
        if log is not None:
            log.close()


class SapienRobotBackend(RobotBackend):
    def __init__(self, data_dir, record_name, asset_dir, output_dir, robot_urdf,
                 llama_dir, adapter_dir, renderer, segmenter, device="cuda",
                 initial_distance=None, camera_to_hand=None, robot_base_position=(-1.0, 0.0, 0.0),
                 approach_start_distance=1.0, approach_step=0.05,
                 approach_start_candidates=None, seed=0):
        self.record_name = record_name
        self.seed = int(seed)
        self.renderer = renderer
        self.segmenter = segmenter
        self.record_dir = Path(output_dir) / record_name
        self.record_dir.mkdir(parents=True, exist_ok=False)
        self.camera_to_hand = np.asarray(
            DEFAULT_CAMERA_TO_HAND if camera_to_hand is None else camera_to_hand,
            dtype=np.float64,
        )
        self.camera_from_hand = np.linalg.inv(self.camera_to_hand)
        self.robot_base_position = np.asarray(robot_base_position, dtype=np.float64)
        self.approach_start_distance = float(approach_start_distance)
        if approach_start_candidates is None:
            approach_start_candidates = [
                value for value in (self.approach_start_distance, 0.75, 0.5, 0.3, 0.2)
                if 0.15 < value <= self.approach_start_distance
            ]
        self.approach_start_candidates = tuple(sorted(set(float(value) for value in approach_start_candidates), reverse=True))
        if not self.approach_start_candidates or min(self.approach_start_candidates) <= 0.15:
            raise ValueError("Approach candidates must be above the minimum distance")
        self.approach_step = float(approach_step)
        if self.approach_start_distance <= 0.15 or not 0 < self.approach_step < self.approach_start_distance:
            raise ValueError("Invalid approach distance configuration")
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required by this SAPIEN backend")
            torch.cuda.set_device(self.device.index or 0)
        self.env = None
        self.robot = None
        self.log = None
        self.model = None
        self.preprocess = None
        self.closed = False
        self.contexts = {}
        self.prediction_log = []
        self.candidate_log = []
        self.motion_log = []
        self.abort_log = []
        self.observation_count = 0
        self.visited = set()
        self.initial_observation = None
        self.approach_start_qpos = None
        try:
            self.replay, self.env, self.camera, self.log = load_simulation(
                data_dir, record_name, asset_dir, self.record_dir / "simulation.log"
            )
            camera_metadata = dict(self.replay["camera_metadata"])
            if initial_distance is not None:
                camera_metadata["dist"] = float(initial_distance)
                self.camera.set_distance(float(initial_distance))
            camera_matrix = np.asarray(self.camera.get_metadata_json()["mat44"])
            self.search_center = camera_matrix[:3, 3] + camera_metadata["dist"] * camera_matrix[:3, 0]
            self.initial_camera_opencv = sapien_camera_to_world(self.camera.get_metadata_json()["mat44"])
            self.camera_opencv = self.initial_camera_opencv.copy()
            self.robot = Robot(
                self.env, str(robot_urdf), self.env.get_material(4, 4, 0.01),
                open_gripper=True,
            )
            self.robot.robot.set_root_pose(Pose(self.robot_base_position.tolist()))
            self.robot_joint_names = [joint.get_name() for joint in self.robot.arm_joints + self.robot.gripper_joints]
            renderer_metadata = self.renderer.metadata()
            self.validator_joint_names = renderer_metadata["joint_names"]
            if len(self.robot_joint_names) != len(self.validator_joint_names) or set(self.robot_joint_names) != set(self.validator_joint_names):
                raise ValueError("SAPIEN and PyBullet joint names differ")
            self.validator_to_robot = np.array([
                self.validator_joint_names.index(name) for name in self.robot_joint_names
            ])
            self.robot_to_validator = np.array([
                self.robot_joint_names.index(name) for name in self.validator_joint_names
            ])
            initial_view = CameraView(
                "initial", self.initial_camera_opencv,
                self.camera.camera.get_camera_matrix()[:3, :3],
            )
            self.initialization = self.renderer.initialize(initial_view)
            if not self.initialization["ik_valid"] or not self.initialization["collision_free"]:
                raise RuntimeError("Initial target pose is not IK-valid and collision-free: %s" % self.initialization)
            self.initial_qpos = self._validator_to_robot(self.initialization["qpos"])
            self.robot.robot.set_qpos(self.initial_qpos.tolist())
            self.robot.robot.set_qvel(np.zeros(len(self.initial_qpos)).tolist())
            for joint, value in zip(self.robot.arm_joints + self.robot.gripper_joints, self.initial_qpos):
                joint.set_drive_target(float(value))
            self.robot.wait_n_steps(20)
            self._sync_camera()
            self.config = {
                "record_name": record_name, "data_dir": str(Path(data_dir).resolve()),
                "asset_dir": str(Path(asset_dir).resolve()), "robot_urdf": str(robot_urdf),
                "llama_dir": str(llama_dir), "adapter_dir": str(adapter_dir),
                "camera_to_hand": self.camera_to_hand.tolist(),
                "robot_base_position": self.robot_base_position.tolist(),
                "initial_distance": float(camera_metadata["dist"]),
                "approach_start_distance": self.approach_start_distance,
                "approach_start_candidates": list(self.approach_start_candidates),
                "approach_step": self.approach_step,
                "prediction_seed": self.seed,
                "renderer_validator": renderer_metadata["config"],
                "robot_joint_names": self.robot_joint_names,
                "validator_joint_names": self.validator_joint_names,
                "initialization": self.initialization,
                "initial_state_assignment": True,
                "full_panda": True,
            }
        except Exception:
            self.close()
            raise

    def _validator_to_robot(self, qpos):
        return np.asarray(qpos, dtype=np.float64)[self.validator_to_robot]

    def _robot_to_validator(self, qpos):
        return np.asarray(qpos, dtype=np.float64)[self.robot_to_validator]

    def _sync_camera(self):
        hand = self.robot.end_effector.get_pose().to_transformation_matrix()
        self.camera_opencv = hand @ self.camera_from_hand
        self.camera.change_pose_by_mat(self.camera_opencv @ SAPIEN_FROM_OPENCV.T)
        return self.camera_opencv

    def _robot_object_contact(self):
        robot_ids = {link.get_id() for link in self.robot.robot.get_links()}
        object_ids = set(self.env.all_link_ids)
        for contact in self.env.scene.get_contacts():
            first, second = contact.actor1.get_id(), contact.actor2.get_id()
            intersects = (first in robot_ids and second in object_ids) or (second in robot_ids and first in object_ids)
            if intersects and any(abs(point.impulse @ point.impulse) > 1e-4 for point in contact.points):
                return True
        return False

    def _drive_to_qpos(self, target, name, check_contacts=True):
        target = np.asarray(target, dtype=np.float64)
        if target.shape != HOME_QPOS.shape or not np.isfinite(target).all():
            raise ValueError("Invalid target robot state")
        joints = self.robot.arm_joints + self.robot.gripper_joints
        started = time.perf_counter()
        collision = False
        steps_used = 0
        for step in range(4000):
            steps_used = step + 1
            for joint, value in zip(joints, target):
                joint.set_drive_target(float(value))
                joint.set_drive_velocity_target(0.0)
            self.robot.robot.set_qf(self.robot.robot.compute_passive_force())
            self.env.step()
            self._sync_camera()
            self.env.render()
            if check_contacts and self._robot_object_contact():
                collision = True
                break
            if step >= 499 and step % 100 == 0:
                error = np.linalg.norm(self.robot.robot.get_qpos() - target)
                if error <= 0.01:
                    break
        self.robot.clear_velocity_command()
        self._sync_camera()
        actual = self.robot.robot.get_qpos()
        record = {
            "name": name, "seconds": time.perf_counter() - started,
            "steps_used": steps_used,
            "collision": collision, "target_qpos": target.tolist(), "actual_qpos": actual.tolist(),
            "joint_error": float(np.linalg.norm(actual - target)),
        }
        self.motion_log.append(record)
        return not collision and record["joint_error"] <= 0.1

    def prepare_initial_observation(self):
        view = CameraView("initial", self.initial_camera_opencv, self.camera.camera.get_camera_matrix()[:3, :3])
        actual_camera = self._sync_camera()
        position_error = float(np.linalg.norm(actual_camera[:3, 3] - view.camera_to_world[:3, 3]))
        orientation_error = rotation_error(actual_camera, view.camera_to_world)
        if position_error > 0.03 or orientation_error > 0.25:
            raise RuntimeError("Initial state does not match the requested camera: position_error=%g orientation_error=%g" % (position_error, orientation_error))
        self.renderer.mark_moved(view, self._robot_to_validator(self.robot.robot.get_qpos()))
        self.visited.add("initial")
        self.motion_log.append({
            "name": "initial_state_assignment", "target_qpos": self.initial_qpos.tolist(),
            "actual_qpos": self.robot.robot.get_qpos().tolist(),
            "position_error": position_error, "orientation_error": orientation_error,
        })
        return self.capture_observation()

    def capture_observation(self, reference=None):
        actual_camera = self._sync_camera()
        self.env.render()
        rgb, raw_depth = self.camera.get_observation()
        metadata = self.camera.get_metadata_json()
        identifier = "observation_%04d" % self.observation_count
        self.observation_count += 1
        image_path = self.record_dir / "observations" / (identifier + ".png")
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((rgb * 255).astype(np.uint8)).save(image_path)
        save_array(raw_depth, self.record_dir / "depths" / (identifier + ".npy"))
        reference = self.search_center if reference is None else np.asarray(reference)
        observation = RGBDObservation(
            rgb, linearize_sapien_depth(raw_depth, metadata["near"], metadata["far"]),
            actual_camera, self.camera.camera.get_camera_matrix()[:3, :3],
            {
                "observation_id": identifier, "image_path": str(image_path.resolve()),
                "distance": float(np.linalg.norm(actual_camera[:3, 3] - reference)),
                "raw_depth": raw_depth, "near": metadata["near"], "far": metadata["far"],
                "camera_metadata": metadata, "full_panda": True,
            },
        )
        self.contexts[identifier] = {
            "normal_map": self.camera.get_normal_map(),
            "movable_mask": self.camera.get_movable_link_mask(self.env.movable_link_ids),
            "raw_depth": raw_depth, "camera_to_world_sapien": np.asarray(metadata["mat44"]),
            "near": metadata["near"], "far": metadata["far"],
        }
        if self.initial_observation is None:
            self.initial_observation = observation
        return observation

    def candidate_views(self):
        if self.initial_observation is None:
            raise RuntimeError("Acquire the initial observation before planning")
        views = teacher_candidate_views(self.replay, self.initial_observation)
        views = [view for view in views if view.name not in self.visited]
        validated, self.targets = self.renderer.validate(views, self._robot_to_validator(self.robot.robot.get_qpos()))
        self.candidate_log.append([{
            "name": view.name, "ik_valid": view.ik_valid,
            "collision_free": view.collision_free, "safe": view.safe,
            "feasible": view.feasible, "motion_cost": view.motion_cost,
        } for view in validated])
        return validated

    def move_to_view(self, view):
        if not view.feasible or not hasattr(self, "targets") or view.name not in self.targets:
            return False
        success = self._drive_to_qpos(self._validator_to_robot(self.targets[view.name]), view.name)
        actual_camera = self._sync_camera()
        position_error = float(np.linalg.norm(actual_camera[:3, 3] - view.camera_to_world[:3, 3]))
        orientation_error = rotation_error(actual_camera, view.camera_to_world)
        self.motion_log[-1]["camera_position_error"] = position_error
        self.motion_log[-1]["camera_orientation_error"] = orientation_error
        if position_error > 0.03 or orientation_error > 0.25:
            return False
        if success:
            self.renderer.mark_moved(view, self._robot_to_validator(self.robot.robot.get_qpos()))
            self.visited.add(view.name)
        return success

    def _select_grasp_roll(self, grasp, point, up, name, distance):
        angles = np.arange(8, dtype=np.float64) * (np.pi / 4.0)
        distances = self.approach_start_candidates if distance is None else (distance,)
        views = []
        hands = []
        candidate_distances = []
        for candidate_distance in distances:
            for index, angle in enumerate(angles):
                hand = np.asarray(grasp["hand_to_world"]).copy()
                rotation = Rotation.from_rotvec(up * angle).as_matrix()
                hand[:3, :3] = rotation @ hand[:3, :3]
                hand[:3, 3] = point - up * candidate_distance
                hands.append(hand)
                candidate_distances.append(candidate_distance)
                views.append(CameraView(
                    "%s_d%.3f_roll_%d" % (name, candidate_distance, index),
                    hand @ self.camera_from_hand,
                    self.camera.camera.get_camera_matrix()[:3, :3],
                ))
        validated, targets = self.renderer.validate(
            views, self._robot_to_validator(self.robot.robot.get_qpos())
        )
        record = self.prediction_log[-1]
        record["approach_candidates"] = [{
            "distance": candidate_distances[index], "angle": float(angles[index % len(angles)]),
            "ik_valid": view.ik_valid, "collision_free": view.collision_free,
            "safe": view.safe, "motion_cost": view.motion_cost,
        } for index, view in enumerate(validated)]
        feasible = [view for view in validated if view.feasible]
        if not feasible:
            return None
        distance_by_name = {view.name: value for view, value in zip(validated, candidate_distances)}
        selected = min(
            feasible,
            key=lambda view: (-distance_by_name[view.name], view.motion_cost),
        )
        index = next(i for i, view in enumerate(validated) if view.name == selected.name)
        grasp["hand_to_world_before_roll"] = grasp["hand_to_world"]
        grasp["hand_to_world"] = hands[index].tolist()
        grasp["forward_world"] = hands[index][:3, 0].tolist()
        grasp["left_world"] = hands[index][:3, 1].tolist()
        grasp["roll_radians"] = float(angles[index % len(angles)])
        grasp["roll_selection"] = "largest feasible approach distance, then minimum motion cost over eight suction-axis rolls"
        record["selected_roll_radians"] = grasp["roll_radians"]
        record["feasible_candidate_count"] = len(feasible)
        if distance is None:
            self.approach_start_distance = candidate_distances[index]
            grasp["selected_approach_start_distance"] = self.approach_start_distance
            record["selected_approach_start_distance"] = self.approach_start_distance
        return self._validator_to_robot(targets[selected.name])

    def _predict_grasp(self, observation, plan_approach=False):
        context = self.contexts[observation.metadata["observation_id"]]
        if self.model is None:
            load_result = llama.load(self.config["adapter_dir"], self.config["llama_dir"], str(self.device))
            if isinstance(load_result, RuntimeError):
                raise RuntimeError(str(load_result))
            self.model, self.preprocess = load_result
            self.model.to(self.device).eval()
        with Image.open(observation.metadata["image_path"]) as image:
            tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        prompt = llama.format_prompt("Specify the contact point and gripper direction of manipulating the object.")
        prediction_seed = self.seed + int(not plan_approach)
        generation_started = time.perf_counter()
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(prediction_seed)
            raw = self.model.generate(tensor, [prompt])[0]
        prediction_record = {
            "observation_id": observation.metadata["observation_id"],
            "phase": "initial" if plan_approach else "final",
            "prediction_seed": prediction_seed,
            "source_image": observation.metadata["image_path"],
            "raw_prediction": raw,
            "generation_ms": (time.perf_counter() - generation_started) * 1000.0,
        }
        self.prediction_log.append(prediction_record)
        try:
            validate_manipllm_prediction(raw)
        except ValueError as error:
            prediction_record["error"] = str(error)
            raise
        prediction_record["format_valid"] = True

        def reject(reason):
            prediction_record["rejected_reason"] = reason
            return None

        row, column = [int(value.strip()) for value in raw.split("(")[1].split(")")[0].split(",")]
        mask = context["movable_mask"]
        prediction_record["target_mask_pixels"] = int(mask.sum())
        if mask[row, column] <= 0:
            return reject("contact_not_on_movable_target")
        normal = context["normal_map"][row, column, :3]
        raw_depth = context["raw_depth"]
        if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-6:
            return reject("invalid_surface_normal")
        if not np.isfinite(raw_depth[row, column]) or not 0 <= raw_depth[row, column] < 1:
            return reject("invalid_contact_depth")
        intrinsics = observation.intrinsics
        z = context["near"] * context["far"] / (context["far"] + raw_depth[row, column] * (context["near"] - context["far"]))
        point_camera = np.array([
            (column - intrinsics[0, 2]) / intrinsics[0, 0] * z,
            (row - intrinsics[1, 2]) / intrinsics[1, 1] * z, z, 1.0,
        ])
        position_world = (observation.camera_to_world @ point_camera)[:3]
        bracket_values = raw.split("[")
        up = np.array([int(value) for value in bracket_values[1].split("]")[0].split(",")]) * 0.02
        forward = np.array([int(value) for value in bracket_values[2].split("]")[0].split(",")]) * 0.02
        if up @ normal > 0:
            up = -up
        up_world = normalize(context["camera_to_world_sapien"][:3, :3] @ up)
        forward_camera_world = context["camera_to_world_sapien"][:3, :3] @ forward
        left_world = normalize(np.cross(up_world, forward_camera_world))
        forward_world = normalize(np.cross(left_world, up_world))
        hand_to_world = np.eye(4)
        hand_to_world[:3, 0] = forward_world
        hand_to_world[:3, 1] = left_world
        hand_to_world[:3, 2] = up_world
        grasp = {
            "raw_prediction": raw, "contact_row": row, "contact_column": column,
            "position_world": position_world.tolist(), "up_world": up_world.tolist(),
            "forward_world": forward_world.tolist(), "left_world": left_world.tolist(),
            "hand_to_world": hand_to_world.tolist(),
            "target_part_id": int(self.env.movable_link_ids[int(mask[row, column]) - 1]),
            "source_image": observation.metadata["image_path"],
            "source_distance": observation.metadata["distance"],
            "observation_id": observation.metadata["observation_id"],
        }
        if plan_approach:
            target_qpos = self._select_grasp_roll(
                grasp, position_world, up_world, "approach_start",
                None,
            )
            if target_qpos is None:
                return reject("infeasible_approach_start")
            self.approach_start_qpos = target_qpos
        else:
            target_qpos = self._select_grasp_roll(
                grasp, position_world, up_world, "final_precontact", 0.15,
            )
            if target_qpos is None:
                return reject("infeasible_final_grasp")
            grasp["precontact_distance"] = 0.15
            grasp["contact_distance"] = 0.1
            prediction_record["final_validation"] = "collision-free precontact; intentional suction contact follows"
        return grasp

    def predict_initial_grasp(self, observation):
        try:
            return self._predict_grasp(observation, plan_approach=True)
        except ValueError as error:
            if self.prediction_log:
                self.prediction_log[-1]["rejected_reason"] = str(error)
            return None

    def predict_final_grasp(self, selected_observation):
        try:
            return self._predict_grasp(selected_observation)
        except ValueError as error:
            if self.prediction_log:
                self.prediction_log[-1]["rejected_reason"] = str(error)
            return None

    def _move_pose(self, target, name, steps):
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (4, 4) or not np.isfinite(target).all():
            raise ValueError("Invalid target hand pose")
        started = time.perf_counter()
        for index in range(steps):
            remaining = max(1, steps - index)
            twist = self.robot.calculate_twist(remaining * self.robot.timestep, target)
            velocity = self.robot.compute_joint_velocity_from_twist(twist)
            self.robot.internal_controller(velocity)
            self.env.step()
            self._sync_camera()
            self.env.render()
        self.robot.clear_velocity_command()
        self.robot.wait_n_steps(20)
        actual = self.robot.end_effector.get_pose().to_transformation_matrix()
        error = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
        self.motion_log.append({"name": name, "seconds": time.perf_counter() - started, "position_error": error})
        return error <= 0.08

    def approach_observations(self, initial_grasp, global_observation):
        if self.approach_start_qpos is None:
            return
        if not self._drive_to_qpos(self.approach_start_qpos, "approach_start", check_contacts=False):
            return
        target_point = np.asarray(initial_grasp["position_world"])
        yield self.capture_observation(reference=target_point)
        up = np.asarray(initial_grasp["up_world"])
        orientation = np.asarray(initial_grasp["hand_to_world"])
        distances = np.arange(
            self.approach_start_distance - self.approach_step, 0.149, -self.approach_step
        )
        if not len(distances) or distances[-1] > 0.15 + 1e-9:
            distances = np.append(distances, 0.15)
        try:
            for index, distance in enumerate(distances):
                target = orientation.copy()
                target[:3, 3] = target_point - up * distance
                if not self._move_pose(target, "approach_%03d" % index, 100):
                    raise RuntimeError("Approach did not reach its target pose")
                yield self.capture_observation(reference=target_point)
        finally:
            self.robot.clear_velocity_command()
            self._sync_camera()

    def execute_grasp(self, grasp):
        point = np.asarray(grasp["position_world"])
        up = np.asarray(grasp["up_world"])
        orientation = np.asarray(grasp["hand_to_world"])
        target_id = grasp["target_part_id"]
        self.env.set_target_object_part_actor_id(target_id)
        start_qpos, _, _ = self.env.get_target_part_qpos()
        output = {
            "start_target_part_qpos": start_qpos, "final_target_part_qpos": start_qpos,
            "succ": False, "failure_source": None, "target_displacement": 0.0,
            "displacement_threshold": 0.1, "full_panda": True,
            "source_image": grasp["source_image"], "source_distance": grasp["source_distance"],
            "raw_prediction": grasp["raw_prediction"],
        }
        try:
            start = orientation.copy()
            start[:3, 3] = point - up * 0.15
            if not self._move_pose(start, "execution_start", 500):
                raise RuntimeError("Failed to reach the execution start")
            self.robot.close_gripper()
            self.robot.wait_n_steps(200)
            self._sync_camera()
            final = orientation.copy()
            final[:3, 3] = point - up * 0.1
            if not self._move_pose(final, "execution_contact", 1000):
                raise RuntimeError("Failed to reach the contact pose")
            self.env.scene.create_drive(
                self.robot.end_effector, self.robot.end_effector.get_cmass_local_pose(),
                self.env.target_object_part_actor_link,
                self.env.target_object_part_actor_link.get_cmass_local_pose(),
            )
            pull = orientation.copy()
            pull[:3, 3] = point - up * 0.5
            if not self._move_pose(pull, "execution_pull", 2000):
                raise RuntimeError("Failed to pull the target")
            self.robot.wait_n_steps(200)
            self._sync_camera()
            output["succ"] = True
        except Exception as error:
            output["failure_source"] = "execution_error"
            output["error"] = str(error)
            traceback.print_exc(file=self.log)
        final_qpos, _, _ = self.env.get_target_part_qpos()
        output["final_target_part_qpos"] = final_qpos
        output["target_displacement"] = abs(float(final_qpos - start_qpos))
        output["mani_succ"] = manipulation_success(output, 0.1)
        output["evaluation_protocol"] = "shared_absolute_displacement"
        return output

    def safe_abort(self, reason):
        success = False
        if self.robot is not None:
            success = self._drive_to_qpos(self.initial_qpos, "safe_abort", check_contacts=True)
            self.robot.open_gripper()
        self.abort_log.append({"reason": reason, "returned_home": success})

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.robot is not None:
            self.robot.clear_velocity_command()
        if self.env is not None:
            self.env.close()
        if self.log is not None:
            self.log.close()
        self.renderer.close()
        self.segmenter.close()
        if self.model is not None:
            del self.model
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
