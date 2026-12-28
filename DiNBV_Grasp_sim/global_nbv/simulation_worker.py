import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from .remote_services import load_observation, save_array, view_from_dict, view_to_dict


def renderer_main(args):
    import torch

    from .scene import VGGTPointCloudScene, VGGTReconstructor
    from .simulation_feasibility import PandaViewValidator

    torch.manual_seed(0)
    scene = VGGTPointCloudScene(
        VGGTReconstructor(args.vggt_checkpoint, "cuda"),
        render_backend="mesh", fuse_metric_depth=True,
    )
    validator = PandaViewValidator(
        args.robot_urdf, args.object_urdf, args.object_scale, args.object_qpos,
        camera_to_hand=args.camera_to_hand,
    )
    try:
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            request = json.loads(line)
            action = request["action"]
            if action == "metadata":
                response = {"joint_names": validator.joint_names, "config": validator.config}
            elif action == "initialize":
                response = validator.check_pose(view_from_dict(request["view"]))
            elif action == "update":
                observation = load_observation(request["observation"])
                scene.update(observation, image_path=request["image_path"])
                save_array(scene.voxels.state, request["state"])
                response = {
                    "origin": scene.voxels.origin.tolist(),
                    "shape": list(scene.voxels.shape),
                    "voxel_size": scene.voxels.voxel_size,
                    "state": request["state"],
                    "point_count": len(scene.points),
                    "observed_point_count": scene.observed_point_count,
                    "completion_point_count": scene.completion_point_count,
                }
            elif action == "render":
                image = scene.render(view_from_dict(request["view"]))
                path = Path(request["output"])
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(path.stem + ".tmp.png")
                Image.fromarray(np.clip(image * 255.0, 0, 255).astype(np.uint8)).save(temporary)
                temporary.replace(path)
                response = {"image": str(path)}
            elif action == "validate":
                views = [view_from_dict(record) for record in request["views"]]
                qpos = np.asarray(request["current_qpos"], dtype=np.float64)
                if qpos.shape != validator.current_qpos.shape or not np.isfinite(qpos).all():
                    raise ValueError("Robot state has invalid dimensions")
                validator.current_qpos = qpos
                validator._apply(qpos)
                validated = validator.validate(views)
                response = {
                    "views": [view_to_dict(view) for view in validated],
                    "targets": {view.name: validator._targets[view.name].tolist() for view in views},
                }
            elif action == "mark_moved":
                validator.mark_moved(view_from_dict(request["view"]), request["qpos"])
                response = {}
            else:
                raise ValueError("Unknown renderer action: %s" % action)
            yield response
    finally:
        scene.close()
        validator.close()


def segmenter_main(args):
    import torch

    from .visibility import SAM3TargetSegmenter

    torch.manual_seed(0)
    segmenter = SAM3TargetSegmenter(args.sam3_checkpoint, device="cuda")
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        request = json.loads(line)
        if request["action"] != "segment":
            raise ValueError("Unknown segmenter action: %s" % request["action"])
        image = np.asarray(Image.open(request["image"]).convert("RGB"))
        mask = segmenter.segment(image, request["prompt"])
        if mask is None:
            yield {"detected": False, "mask": None}
            continue
        save_array(mask, request["output"])
        yield {"detected": True, "mask": request["output"], "area": int(mask.sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("renderer", "segmenter"))
    parser.add_argument("--work_dir", required=True)
    parser.add_argument("--vggt_checkpoint")
    parser.add_argument("--robot_urdf")
    parser.add_argument("--object_urdf")
    parser.add_argument("--object_scale", type=float)
    parser.add_argument("--object_qpos", type=json.loads)
    parser.add_argument("--camera_to_hand", type=json.loads)
    parser.add_argument("--sam3_checkpoint")
    args = parser.parse_args()
    Path(args.work_dir).mkdir(parents=True, exist_ok=True)
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    generator = renderer_main(args) if args.mode == "renderer" else segmenter_main(args)
    try:
        for response in generator:
            protocol.write(json.dumps({"ok": True, **response}) + "\n")
            protocol.flush()
    except Exception as error:
        traceback.print_exc()
        protocol.write(json.dumps({"ok": False, "error": str(error)}) + "\n")
        protocol.flush()
        raise


if __name__ == "__main__":
    main()
