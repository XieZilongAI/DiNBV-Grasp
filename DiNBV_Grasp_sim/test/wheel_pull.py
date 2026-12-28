import numpy as np
from contact_ranker import read
from prediction_formats import _direction, manipllm_contact
from semantic_pull import action
from semantic_views import PROMPTS


MODES = ("normal", "lift", "roll", "reverse")


def is_wheel(row):
    p = row["part"]
    return bool(p and p["quality"] >= .1 and
                "wheel" in PROMPTS[row["scene"].split("_")[1]][p["query"]].split())


def wheel_pose(src, part, mode):
    """Tilt from the nominal contact axis towards an image-plane tangent."""
    d, pixel, pred = part["distance"], tuple(part["pixel"]), part["normal"]
    if mode == "normal":
        return pred
    md = read(src/("camera_metadata_dist%.3fm.json" % d))
    down = -np.asarray(md["mat44"])[2, :3]
    up = np.asarray(_direction(pred, r"gripper\s+up"))
    up /= np.linalg.norm(up)
    if up[0] < 0:
        up *= -1
    direction = down if mode == "lift" else np.array([0., 1. if mode == "roll" else -1., 0.])
    tangent = direction - up*(direction @ up)
    if np.linalg.norm(tangent) < .1:
        return pred
    tilted = up + .85*tangent/np.linalg.norm(tangent)
    tilted /= np.linalg.norm(tilted)
    # action() interpolates the supplied vector with the input. Solve for
    # the unit vector whose blend yields the prescribed oblique direction.
    cos = tilted @ up
    scale = .35*cos + np.sqrt(.65**2 - .35**2*(1-cos**2))
    blend = (scale*tilted-.35*up)/.65
    result = action(pred, pixel, blend)
    if manipllm_contact(result) != pixel:
        raise ValueError("Contact changed")
    return result
