import re
import numpy as np
from contact_ranker import feasible, read
from prediction_formats import _direction, validate_manipllm_prediction
from semantic_pull import action, normal_at
from semantic_views import PROMPTS, VIEWS


def mode_for(row):
    part = row["part"]
    if not part or part["quality"] < .1:
        return "base"
    label = PROMPTS[row["scene"].split("_")[1]][part["query"]]
    if re.search(r"\b(lid|cap|top|shade|head)\b", label):
        return "upper"
    return "other"


def axes_at(predictions, pixel, normal):
    """Estimate each unsigned gripper axis from its second moment."""
    def axis(name):
        a = np.array([_direction(t, name) for t in predictions], float)
        a /= np.linalg.norm(a, axis=1)[:, None]
        _, v = np.linalg.eigh(a.T @ a)
        return v[:, -1] * (1 if v[:, -1] @ a[0] >= 0 else -1)

    up = axis(r"gripper\s+up")
    front = axis(r"gripper\s+forward")
    if abs(up @ front) > .95:
        return action(predictions[0], pixel, normal)
    template = ("The contact point is (%d, %d), the gripper up direction is %s "
                "the gripper forward direction is %s" % (
                    *pixel, np.rint(up*50).astype(int).tolist(), np.rint(front*50).astype(int).tolist()))
    return action(template, pixel, normal)


def aligned_pose(src, preds, prefix, distance, pixel):
    if distance not in prefix:
        raise ValueError("Outside observed prefix")
    md = read(src/("camera_metadata_dist%.3fm.json" % distance))
    depth = np.load(src/("camera_depth_dist%.3fm.npy" % distance))
    poses = []

    for d in [distance] + [v for v in VIEWS if v != distance and v in prefix]:
        pose = read(preds/("pred_dist%.3f.json" % d))
        try:
            validate_manipllm_prediction(pose)
        except ValueError:
            if d == distance:
                return None
            continue
        view = read(src/("camera_metadata_dist%.3fm.json" % d))
        if not np.allclose(np.array(view["mat44"])[:3, :3], np.array(md["mat44"])[:3, :3]):
            continue
        poses.append(pose)
    result = axes_at(poses, pixel, normal_at(depth, md, pixel))
    return dict(distance=distance, refined=result) if feasible(depth, result) else None
