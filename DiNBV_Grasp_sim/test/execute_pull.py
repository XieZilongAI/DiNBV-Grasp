import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from contact_ranker import read
from hybrid_distance_selector.evaluation import manipulation_success
from prediction_formats import manipllm_contact


def choose(row, config):
    part = row["part"]
    if (part and part["quality"] >= config["minimum"] and part["gap"] >= config["gap"]
            and row["confidence"] <= config["maximum"]):
        return config["action"]
    return "base"


def check_contact_geometry(src, d, actual, masks):
    """Post-execution validation only. Never supply labels to the selection policy."""
    from semantic_pull import unproject
    md = read(src/("camera_metadata_dist%.3fm.json" % d))
    cam = actual["camera_metadata_init"]
    for key in ("dist", "mat44", "camera_matrix", "near", "far", "height", "width"):
        if not np.allclose(cam[key], md[key], atol=1e-6, rtol=0):
            raise ValueError("Different camera for " + src.name)
    if not actual["contact_valid"] or d < 1.:
        raise ValueError("Need a measured far-field contact for " + src.name)
    md_mask = read(masks/src.name/"masks_complete.json")
    original_dir = (src/("camera_rgb_dist%.3fm.png" % d)).resolve().parent
    if (md_mask["record"] != src.name or md_mask["source_render_sha256"] !=
            hashlib.sha256((original_dir/"render_complete.json").read_bytes()).hexdigest()):
        raise ValueError("Mask provenance mismatch")
    mask = np.load(masks/src.name/("camera_movable_mask_dist%.1fm.npy" % d))
    depth = np.load(src/("camera_depth_dist%.3fm.npy" % d))
    point = tuple(actual["contact_pixel"])
    if (int(mask[point]) != actual["target_object_part_joint_id"]+1
            or not 0 <= depth[point] < 1):
        raise ValueError("Different contact for " + src.name)
    world = (np.array(md["mat44"]) @ np.r_[unproject(depth, md, *point), 1.])[:3]
    delta = float(np.linalg.norm(world-actual["touch_position_world_xyz_start"]))
    if not np.isfinite(delta) or delta > 1e-4:
        raise ValueError("Contact differs by more than 0.1 mm for " + src.name)
    return delta


def execute(args, row, mode):
    scene = row["scene"]
    part = row["part"]
    d = part["distance"]
    out = args.out/mode/scene
    pred = "pred_dist%.3f.json" % d
    label = out/("dist_%.3f_result.json" % d)
    if not args.resume or not (out/"process.json").exists():
        out.mkdir(parents=True)
        (out/pred).write_text(json.dumps(part[mode]))
        cmd = [sys.executable, "test_one_distance_clean.py", "--data_dir", str(args.root/"data"),
               "--record_name", scene, "--out_dir", str(out.parent), "--camera_distance", "%.3f" % d,
               "--prediction_file", pred, "--no_gui", "--use_mask", "False", "--asset_dir", str(args.assets),
               "--displacement_threshold", "0.1", "--distance_decimals", "3"]
        with (out/"sim.log").open("x") as log:
            result = subprocess.run(cmd, cwd=Path(__file__).resolve().parent, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=300)
        (out/"process.json").write_text(json.dumps(dict(command=cmd, returncode=result.returncode)))
    code = read(out/"process.json")["returncode"]
    if code == -11 and not label.exists() and (out/"viz_start_pose.png").exists():

        if read(out/pred) != part[mode]:
            raise ValueError("Failed action input changed")
        return dict(distance=d, success=False, contact=True, motion=None, error="simulator_sigsegv")
    if code:
        raise RuntimeError("Simulation failed (%d), see %s" % (code, out/"sim.log"))
    actual = read(label)
    if (read(out/pred) != part[mode] or actual["contact_pixel"] != list(manipllm_contact(part[mode]))
            or actual["mani_succ"] != manipulation_success(actual)):
        raise ValueError("Action check failed for " + scene)
    record = dict(distance=d, success=actual["mani_succ"], contact=actual["contact_valid"],
                  motion=actual.get("target_displacement"))
    src = args.root/"data"/scene
    with Image.open(out/"rgb_img.png") as a, Image.open(src/("camera_rgb_dist%.3fm.png" % d)) as b:
        if not np.array_equal(np.asarray(a), np.asarray(b)):
            if not getattr(args, "verify_far_contacts", None):
                raise ValueError("Simulation RGB differs for " + scene)
            record.update(rgb_match=False, contact_delta_m=check_contact_geometry(
                src, d, actual, args.verify_far_contacts))
    if (out/"verified.json").exists():
        if read(out/"verified.json") != record:
            raise ValueError("Replay data changed")
    else:
        (out/"verified.json").write_text(json.dumps(record))
    return record
