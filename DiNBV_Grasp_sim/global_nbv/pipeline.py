from abc import ABC, abstractmethod

from .planner import GlobalNBVPlanner
from .types import PipelineResult, RGBDObservation


class RobotBackend(ABC):
    @abstractmethod
    def candidate_views(self):
        raise NotImplementedError

    @abstractmethod
    def move_to_view(self, view):
        raise NotImplementedError

    @abstractmethod
    def capture_observation(self):
        raise NotImplementedError

    @abstractmethod
    def predict_initial_grasp(self, observation):
        raise NotImplementedError

    @abstractmethod
    def approach_observations(self, initial_grasp, global_observation):
        raise NotImplementedError

    @abstractmethod
    def predict_final_grasp(self, selected_observation):
        raise NotImplementedError

    @abstractmethod
    def execute_grasp(self, grasp):
        raise NotImplementedError

    @abstractmethod
    def safe_abort(self, reason):
        raise NotImplementedError


class TwoStageNBVPipeline:
    def __init__(self, backend: RobotBackend, planner: GlobalNBVPlanner,
                 local_selector, visibility_estimator, target_category: str,
                 target_instruction: str):
        self.backend = backend
        self.planner = planner
        self.local_selector = local_selector
        self.visibility_estimator = visibility_estimator
        self.target_category = target_category
        self.target_instruction = target_instruction

    def _visibility(self, observation):
        return self.visibility_estimator.evaluate(
            observation.rgb, observation.depth,
            self.target_category, self.target_instruction,
        )

    def _abort(self, reason, stage1_views, history, stage2_views=0):
        self.backend.safe_abort(reason)
        return PipelineResult(
            "aborted", reason, stage1_views, stage2_views, history=history
        )

    def run(self, initial_observation: RGBDObservation, initial_image_path=None):
        history = []
        observation = initial_observation
        self.planner.scene.update(observation, image_path=initial_image_path)
        visibility, mask = self._visibility(observation)
        target_detected = mask is not None
        stage1_views = 1
        history.append({"stage": 1, "view": "initial", "visibility": visibility})
        exploration_step = 0
        while self.planner.should_continue(exploration_step, visibility):
            views = self.backend.candidate_views()
            selected, scores = self.planner.select_next_best_view(
                views, visibility, target_detected, self.target_instruction
            )
            if selected is None:
                return self._abort("no_feasible_view", stage1_views, history)
            self.backend.move_to_view(selected)
            observation = self.backend.capture_observation()
            if not isinstance(observation, RGBDObservation):
                return self._abort("invalid_observation", stage1_views, history)
            image_path = observation.metadata.get("image_path")
            self.planner.scene.update(observation, image_path=image_path)
            visibility, mask = self._visibility(observation)
            target_detected = target_detected or mask is not None
            exploration_step += 1
            stage1_views += 1
            history.append({
                "stage": 1, "view": selected.name, "visibility": visibility,
                "target_detected": target_detected,
                "scores": [candidate.total for candidate in scores],
            })

        initial_grasp = self.backend.predict_initial_grasp(observation)
        if initial_grasp is None:
            return self._abort("no_feasible_initial_grasp", stage1_views, history)

        self.local_selector.reset()
        for rgb, depth, distance in self.backend.approach_observations(
            initial_grasp, observation
        ):
            update = self.local_selector.update(rgb, depth, distance)
            history.append({
                "stage": 2, "distance": distance, "score": update.score,
                "best_distance": update.best_distance, "reason": update.reason,
            })
            if update.should_stop:
                break
        selected_observation = self.local_selector.best_observation
        if selected_observation is None:
            return self._abort(
                "no_approach_observation", stage1_views, history
            )
        final_grasp = self.backend.predict_final_grasp(selected_observation)
        if final_grasp is None:
            return self._abort(
                "no_feasible_final_grasp", stage1_views, history,
                self.local_selector.tracker.views,
            )
        self.backend.execute_grasp(final_grasp)
        return PipelineResult(
            "executed", "execution_completed", stage1_views,
            self.local_selector.tracker.views, grasp=final_grasp, history=history,
        )
