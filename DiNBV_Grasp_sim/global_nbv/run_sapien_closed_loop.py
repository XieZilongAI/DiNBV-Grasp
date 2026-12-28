import hashlib
import json
import time
import traceback
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import numpy as np

from hybrid_distance_selector.atomic_io import atomic_json_dump
from hybrid_distance_selector.evaluation import load_split_manifest, manipulation_success
from .pipeline import TwoStageNBVPipeline
from .planner import GlobalNBVPlanner
from .remote_services import start_renderer, start_segmenter
from .sapien_backend import SapienRobotBackend, capture_reference
from .student import SemanticViewStudent
from .visibility import DepthCorrectedVisibility
from hybrid_distance_selector.online_selector import DistanceAwareViewSelector


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    files = [
        "global_nbv/pipeline.py", "global_nbv/planner.py",
        "global_nbv/sapien_backend.py", "global_nbv/remote_services.py",
        "global_nbv/simulation_worker.py", "global_nbv/simulation_feasibility.py",
        "global_nbv/visibility.py", "global_nbv/student.py",
        "hybrid_distance_selector/online_selector.py",
        "hybrid_distance_selector/feature_extractor.py",
    ]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}


def save_reference(output, category, record_name, observation, mask, replay):
    area, target_depth = DepthCorrectedVisibility._measure(mask, observation.depth)
    root = output / "calibration"
    root.mkdir(parents=True, exist_ok=True)
    path = root / (category + ".json")
    record = {
        "category": category, "record": record_name, "area_pixels": area,
        "target_depth_m": target_depth,
        "source_input_sha256": hashlib.sha256(Path(observation.metadata["image_path"]).read_bytes()).hexdigest(),
        "source_camera_distance_m": observation.metadata["distance"],
        "source_success_label": replay.get("mani_succ"),
        "mask_path": str(path.with_suffix(".npy")),
        "source_observation_path": str(observation.metadata["image_path"]),
        "unoccluded_robot_free_capture": True,
    }
    if path.is_file():
        if json.loads(path.read_text()) != record:
            raise ValueError("Visibility calibration differs from the existing reference")
    else:
        from .remote_services import save_array
        save_array(mask, path.with_suffix(".npy"))
        atomic_json_dump(record, path, indent=2)
    return area, target_depth, record


def run_trial(args, record_name, output_root):
    category = record_name.split("_")[1]
    replay_path = Path(args.data_dir) / record_name / "result.json"
    replay = json.loads(replay_path.read_text())
    reference_path = output_root / "calibration" / (category + ".json")
    if reference_path.is_file():
        reference = json.loads(reference_path.read_text())
        if reference["record"] == record_name:
            raise ValueError("Visibility reference must be independent of the evaluation trial")
        area, target_depth = reference["area_pixels"], reference["target_depth_m"]
    else:
        reference_observation, reference_replay = capture_reference(
            args.data_dir, args.reference_record, args.asset_dir,
            output_root / "reference_inputs",
        )
        if reference_observation is None:
            raise RuntimeError("Reference capture failed")
        reference_segmenter = start_segmenter(
            args.segmenter_python, args.segmenter_gpu,
            output_root / "reference_segmenter", args.sam3_checkpoint,
        )
        try:
            mask = reference_segmenter.segment(reference_observation.rgb, category)
        finally:
            reference_segmenter.close()
        if mask is None:
            raise RuntimeError("SAM3 could not detect the independent reference target")
        area, target_depth, reference = save_reference(
            output_root, category, args.reference_record,
            reference_observation, mask, reference_replay,
        )
    if reference["record"] == record_name:
        raise ValueError("Visibility reference must not be the evaluation scene")
    if category != args.reference_record.split("_")[1]:
        raise ValueError("Reference category differs from the trial category")
    if reference.get("source_success_label") not in (True, "True"):
        raise ValueError("Visibility calibration requires an unoccluded successful reference")

    renderer = start_renderer(
        args.renderer_python, args.renderer_gpu, output_root / "services" / record_name / "renderer",
        args.vggt_checkpoint, args.robot_urdf,
        Path(args.asset_dir) / record_name.split("_")[0] / "mobility.urdf",
        replay["scale"], replay["joint_angles"], np.diag([-1.0, -1.0, 1.0, 1.0]),
    )
    segmenter = start_segmenter(
        args.segmenter_python, args.segmenter_gpu,
        output_root / "services" / record_name / "segmenter", args.sam3_checkpoint,
    )
    backend = None
    started = time.time()
    if not isinstance(record_name, str) or not isinstance(output_root, Path):
        raise TypeError("Invalid trial output path inputs")
    result_path = output_root / record_name / "result.json"
    try:
        backend = SapienRobotBackend(
            args.data_dir, record_name, args.asset_dir, output_root,
            args.robot_urdf, args.llama_dir, args.adapter_dir,
            renderer, segmenter, device="cuda", initial_distance=args.initial_distance,
            seed=args.seed,
        )
        initial = backend.prepare_initial_observation()
        visibility = DepthCorrectedVisibility({category: (area, target_depth)}, segmenter)
        student = SemanticViewStudent(device="cuda", checkpoint=args.student_checkpoint)
        planner = GlobalNBVPlanner(
            renderer, semantic_student=student, max_steps=5,
            visibility_threshold=0.75, motion_penalty=1.0,
        )
        selector = DistanceAwareViewSelector(
            args.discriminator, category, (0.15, 1.0), tau=0.8,
            d_min=0.15, device="cuda", depth_mode="sapien", projection_seed=0,
        )
        pipeline = TwoStageNBVPipeline(
            backend, planner, selector, visibility, category,
            "Grasp the %s" % category,
        )
        if args.direct_backend_test:
            initial_grasp = backend.predict_initial_grasp(initial)
            result = pipeline.run_stage2(initial, initial_grasp)
        else:
            result = pipeline.run(initial, initial.metadata["image_path"])
        execution = result.execution
        success = bool(execution and manipulation_success(execution, 0.1))
        record = {
            "sample": record_name, "status": result.status, "reason": result.reason,
            "success": success, "direct_backend_test": args.direct_backend_test,
            "stage1_observations": result.stage1_observations,
            "stage2_observations": result.stage2_observations,
            "history": result.history, "grasp": result.grasp, "execution": execution,
            "backend_config": backend.config, "motion_log": backend.motion_log,
            "prediction_log": backend.prediction_log, "candidate_log": backend.candidate_log,
            "abort_log": backend.abort_log,
            "reference": reference, "seconds": time.time() - started,
        }
        atomic_json_dump(record, result_path, indent=2)
        return record
    except Exception as error:
        abort_error = None
        if backend is not None:
            try:
                backend.safe_abort("runner_error")
            except Exception as abort_exception:
                abort_error = str(abort_exception)
        record = {
            "sample": record_name, "status": "error", "reason": str(error),
            "success": False, "traceback": traceback.format_exc(),
            "direct_backend_test": args.direct_backend_test,
            "backend_config": None if backend is None else backend.config,
            "motion_log": [] if backend is None else backend.motion_log,
            "prediction_log": [] if backend is None else backend.prediction_log,
            "candidate_log": [] if backend is None else backend.candidate_log,
            "abort_log": [] if backend is None else backend.abort_log,
            "safe_abort_error": abort_error,
            "reference": reference, "seconds": time.time() - started,
        }
        atomic_json_dump(record, result_path, indent=2)
        raise
    finally:
        if backend is not None:
            backend.close()
        else:
            renderer.close()
            segmenter.close()


def main():
    parser = ArgumentParser(description="Run the real SAPIEN full-Panda two-stage pipeline")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--asset_dir", required=True)
    parser.add_argument("--robot_urdf", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--record_name", required=True)
    parser.add_argument("--reference_record", required=True)
    parser.add_argument("--split_file", required=True)
    parser.add_argument("--llama_dir", required=True)
    parser.add_argument("--adapter_dir", required=True)
    parser.add_argument("--discriminator", required=True)
    parser.add_argument("--student_checkpoint", required=True)
    parser.add_argument("--vggt_checkpoint", required=True)
    parser.add_argument("--sam3_checkpoint", required=True)
    parser.add_argument("--renderer_python", required=True)
    parser.add_argument("--segmenter_python", required=True)
    parser.add_argument("--renderer_gpu", type=int, default=0)
    parser.add_argument("--segmenter_gpu", type=int, default=1)
    parser.add_argument("--initial_distance", type=float, default=None)
    parser.add_argument("--direct_backend_test", action="store_true", help="Run approach and execution from the initial observation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = load_split_manifest(args.split_file)
    if args.record_name not in manifest["splits"]["test_seen"] + manifest["splits"]["test_unseen"]:
        raise ValueError("Closed-loop evaluation is restricted to test scenes")
    if args.reference_record not in {
        name for names in manifest["splits"].values() for name in names
    }:
        raise ValueError("Reference scene is not in the declared instance-isolated split")
    if args.record_name == args.reference_record:
        raise ValueError("Reference and evaluation scenes must differ")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": vars(args), "created_at": datetime.now().astimezone().isoformat(),
        "source_sha256": source_hashes(), "scope": "Panda closed-loop simulation",
        "direct_backend_test": args.direct_backend_test,
    }
    config_path = output / "run_config.json"
    if config_path.is_file() and json.loads(config_path.read_text()) != metadata:
        raise ValueError("Existing closed-loop run configuration differs: %s" % config_path)
    atomic_json_dump(metadata, config_path, indent=2)
    result = run_trial(args, args.record_name, output)
    atomic_json_dump({
        "trials": 1, "successes": int(result["success"]),
        "direct_backend_test": args.direct_backend_test,
        "abort_rate": float(result["status"] == "aborted"),
        "result_file": str(output / args.record_name / "result.json"),
    }, output / "summary.json", indent=2)
    print(json.dumps({key: result[key] for key in ("sample", "status", "reason", "success", "stage1_observations", "stage2_observations")}), flush=True)


if __name__ == "__main__":
    main()
