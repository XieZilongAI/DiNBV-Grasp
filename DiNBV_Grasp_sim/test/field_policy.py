import cv2
import numpy as np
from pull_field import field_contact
from pull_refine import aligned_pose, mode_for
from pull_tokens import VIEWS


def alternative(row, src, preds, prefix, heads, descriptors):
    if mode_for(row) == "base":
        return None
    if set(descriptors) != set(prefix).intersection(VIEWS):
        raise ValueError("Descriptors do not match visible views")
    cat = row["scene"].split("_")[1]
    head = heads.get(cat, heads["shared"])
    branch = "specialist" if cat in heads else "shared"
    point = field_contact(src, descriptors, head)
    if not point:
        return None
    pose = aligned_pose(src, preds, prefix, *point)
    if pose is None:
        return None
    old = row["part"]
    score = None
    if old["distance"] in descriptors:
        x = descriptors[old["distance"]]
        x = x/np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        field = cv2.resize(x @ head[:-1]+head[-1], (336, 336), interpolation=cv2.INTER_LINEAR)
        score = float(np.clip(field[tuple(old["pixel"])], 0, 1))
    return dict(scene=row["scene"], branch=branch, quality=old["quality"], support=score, part=pose)


def replace(candidate, rule):
    if candidate is None:
        return False
    value = candidate[rule["feature"]]
    return value is not None and value <= rule["threshold"]
