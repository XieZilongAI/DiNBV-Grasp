from dataclasses import replace

import numpy as np


class PandaViewValidator:
    def __init__(self, urdf_path, object_urdf_path, object_scale, object_qpos,
                 robot_base_position=(-1.0, 0.0, 0.0), robot_scale=1.2,
                 position_tolerance=0.03, orientation_tolerance=0.25,
                 path_steps=16, camera_to_hand=None):
        try:
            import pybullet as pb
            from scipy.spatial.transform import Rotation
        except ImportError as error:
            raise RuntimeError(
                "Stage I feasibility requires global_nbv/requirements_renderer.txt"
            ) from error
        self.pb = pb
        self.Rotation = Rotation
        self.path_steps = int(path_steps)
        self.position_tolerance = float(position_tolerance)
        self.orientation_tolerance = float(orientation_tolerance)
        self.camera_to_hand = np.eye(4) if camera_to_hand is None else np.asarray(camera_to_hand, dtype=np.float64)
        if self.camera_to_hand.shape != (4, 4) or not np.isfinite(self.camera_to_hand).all():
            raise ValueError("camera_to_hand must be a finite 4x4 transform")
        rotation = self.camera_to_hand[:3, :3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1.0):
            raise ValueError("camera_to_hand must contain a proper rotation")
        self.camera_from_hand = np.linalg.inv(self.camera_to_hand)
        self.config = {
            "urdf_path": str(urdf_path), "object_urdf_path": str(object_urdf_path),
            "object_scale": float(object_scale), "object_qpos": list(object_qpos),
            "robot_base_position": list(robot_base_position), "robot_scale": robot_scale,
            "position_tolerance": position_tolerance,
            "orientation_tolerance": orientation_tolerance, "path_steps": path_steps,
            "camera_to_hand": self.camera_to_hand.tolist(),
            "ik_rest_pose_count": 4,
        }
        pb.connect(pb.DIRECT)
        self.robot = pb.loadURDF(
            str(urdf_path), basePosition=robot_base_position,
            globalScaling=robot_scale, useFixedBase=True,
        )
        self.object = pb.loadURDF(
            str(object_urdf_path), globalScaling=object_scale, useFixedBase=True
        )
        self.table = pb.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=pb.createCollisionShape(
                pb.GEOM_BOX, halfExtents=[1.5, 1.5, 0.01]
            ),
            basePosition=[0.0, 0.0, -0.01],
        )
        object_joints = [
            index for index in range(pb.getNumJoints(self.object))
            if pb.getJointInfo(self.object, index)[2] != pb.JOINT_FIXED
        ]
        if len(object_joints) != len(object_qpos):
            raise ValueError("Object joint-state length differs from the URDF")
        for index, value in zip(object_joints, object_qpos):
            pb.resetJointState(self.object, index, float(value))
        self.joint_indices = [
            index for index in range(pb.getNumJoints(self.robot))
            if pb.getJointInfo(self.robot, index)[2] in (pb.JOINT_REVOLUTE, pb.JOINT_PRISMATIC)
        ]
        self.end_effector = next(
            index for index in range(pb.getNumJoints(self.robot))
            if pb.getJointInfo(self.robot, index)[12].decode() == "panda_hand"
        )
        self.limits = np.asarray([
            [pb.getJointInfo(self.robot, index)[8], pb.getJointInfo(self.robot, index)[9]]
            for index in self.joint_indices
        ])
        self.joint_names = [
            pb.getJointInfo(self.robot, index)[1].decode()
            for index in self.joint_indices
        ]
        self.current_qpos = np.zeros(len(self.joint_indices), dtype=np.float64)
        self.current_qpos[:7] = [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785]
        for index in range(7, len(self.current_qpos)):
            self.current_qpos[index] = self.limits[index, 1]
        self.allowed_link_contacts = self._allowed_contacts()
        self._targets = {}
        self.config["initial_qpos"] = self.current_qpos.tolist()
        self._apply(self.current_qpos)

    def _allowed_contacts(self):
        count = self.pb.getNumJoints(self.robot)
        parents = list(range(count + 1))

        def root(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        allowed = set()
        for index in range(count):
            info = self.pb.getJointInfo(self.robot, index)
            allowed.add(frozenset((info[16], index)))
            if info[2] == self.pb.JOINT_FIXED:
                left, right = root(index + 1), root(info[16] + 1)
                if left != right:
                    parents[right] = left
        for first in range(-1, count):
            for second in range(first + 1, count):
                if root(first + 1) == root(second + 1):
                    allowed.add(frozenset((first, second)))
        return allowed

    def _apply(self, qpos):
        for index, value in zip(self.joint_indices, qpos):
            self.pb.resetJointState(self.robot, index, float(value))

    def _collides(self):
        pb = self.pb
        if pb.getClosestPoints(self.robot, self.object, 0.0):
            return True
        for contact in pb.getClosestPoints(self.robot, self.table, 0.0):
            if contact[3] not in (-1, 0):
                return True
        for contact in pb.getClosestPoints(self.robot, self.robot, 0.0):
            if contact[3] != contact[4] and frozenset((contact[3], contact[4])) not in self.allowed_link_contacts:
                return True
        return False

    def _solve(self, view):
        hand_target = view.camera_to_world @ self.camera_to_hand
        position = hand_target[:3, 3]
        orientation = self.Rotation.from_matrix(
            hand_target[:3, :3]
        ).as_quat()
        rest_poses = [self.current_qpos.copy()]
        for arm_pose in (
            [0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4],
            [0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0],
            [-0.5, 0.2, 0.5, -1.8, -0.4, 1.8, 0.0],
        ):
            rest_poses.append(np.concatenate([
                np.asarray(arm_pose), self.current_qpos[7:],
            ]))
        best_qpos = None
        best_error = float("inf")
        for rest in rest_poses:
            self._apply(rest)
            solution = self.pb.calculateInverseKinematics(
                self.robot, self.end_effector, position.tolist(), orientation.tolist(),
                lowerLimits=self.limits[:, 0].tolist(),
                upperLimits=self.limits[:, 1].tolist(),
                jointRanges=(self.limits[:, 1] - self.limits[:, 0]).tolist(),
                restPoses=rest.tolist(), maxNumIterations=200,
                residualThreshold=1e-5,
            )
            qpos = np.asarray(solution, dtype=np.float64)
            if len(qpos) != len(self.joint_indices):
                raise ValueError("Unexpected IK solution dimension")
            if not np.isfinite(qpos).all():
                continue
            self._apply(qpos)
            actual = self.pb.getLinkState(self.robot, self.end_effector)
            position_error = float(np.linalg.norm(actual[0] - position))
            relative_rotation = self.Rotation.from_quat(actual[1]).inv()
            orientation_error = (
                self.Rotation.from_quat(orientation) * relative_rotation
            ).magnitude()
            error = position_error + orientation_error
            if error < best_error:
                best_error, best_qpos = error, qpos.copy()
            if (
                position_error <= self.position_tolerance
                and orientation_error <= self.orientation_tolerance
                and np.all(qpos >= self.limits[:, 0] - 1e-5)
                and np.all(qpos <= self.limits[:, 1] + 1e-5)
            ):
                return qpos, True
        return best_qpos, False

    def check_pose(self, view):
        qpos, ik_valid = self._solve(view)
        if qpos is None:
            qpos = self.current_qpos.copy()
        self._apply(qpos)
        collision_free = bool(ik_valid and not self._collides())
        self._apply(self.current_qpos)
        return {
            "qpos": qpos.tolist(), "ik_valid": bool(ik_valid),
            "collision_free": collision_free,
        }

    def validate(self, views):
        validated = []
        for view in views:
            qpos, ik_valid = self._solve(view)
            if qpos is None:
                qpos = self.current_qpos.copy()
            collision_free = False
            if ik_valid:
                collision_free = True
                for fraction in np.linspace(0.0, 1.0, self.path_steps):
                    qpos_step = self.current_qpos + fraction * (qpos - self.current_qpos)
                    self._apply(qpos_step)
                    if self._collides():
                        collision_free = False
                        break
            motion_cost = float(np.linalg.norm(qpos - self.current_qpos))
            validated.append(replace(
                view, ik_valid=view.ik_valid and ik_valid,
                collision_free=view.collision_free and collision_free,
                safe=view.safe and ik_valid, motion_cost=motion_cost,
            ))
            self._targets[view.name] = qpos
        self._apply(self.current_qpos)
        return validated

    def mark_moved(self, view, qpos=None):
        if qpos is None:
            qpos = self._targets[view.name]
        qpos = np.asarray(qpos, dtype=np.float64)
        if qpos.shape != self.current_qpos.shape or not np.isfinite(qpos).all():
            raise ValueError("Moved robot state has an invalid shape or values")
        if np.any(qpos < self.limits[:, 0] - 1e-4) or np.any(qpos > self.limits[:, 1] + 1e-4):
            raise ValueError("Moved robot state exceeds joint limits")
        self.current_qpos = qpos.copy()
        self._apply(self.current_qpos)

    def close(self):
        if self.pb.isConnected():
            self.pb.disconnect()
