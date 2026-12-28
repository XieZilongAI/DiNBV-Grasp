"""Choose a lever pad, textured roller or flat cap from the observed prefix."""
import cv2
import numpy as np
from PIL import Image

from contact_ranker import read
from focus_pull import margin, propose
from pull_refine import aligned_pose
from semantic_pull import unproject
from textured_control import roller


def surfaces(src, d, heat):
    depth = np.load(src/("camera_depth_dist%.3fm.npy" % d))
    with Image.open(src/("camera_rgb_dist%.3fm.png" % d)) as im:
        rgb = np.asarray(im.convert("RGB"))
    valid = (depth >= 0) & (depth < 1)
    rr, cc = np.nonzero(valid)
    if len(rr) < 64:
        return
    md = read(src/("camera_metadata_dist%.3fm.json" % d))
    h = unproject(depth, md, rr, cc) @ np.asarray(md["mat44"])[2, :3]
    low, high = np.percentile(h, [1, 99])
    if high-low < .01:
        return
    elevation = np.zeros_like(depth)
    elevation[rr, cc] = (h-low)/(high-low)
    prob = cv2.resize(heat, depth.shape[::-1], interpolation=cv2.INTER_LINEAR)
    brightness = rgb.max(2)
    # Prefer a broad contrasting button over a narrow wheel. Small gaps
    # in the housing are dark too, but have insufficient finger clearance.
    dark = brightness < .28*np.median(brightness[valid])
    pad = valid & dark & (elevation > .55)
    # The central face of a cap is separated from its rim by a depth or colour edge.
    edge = cv2.Canny(rgb, 25, 60) > 0
    cap = valid & (elevation > .96) & ~edge
    for label, mask, clearance in (("pad", pad, 3.), ("cap", cap, 4.)):
        m = margin(mask)
        if m.max() < clearance:
            continue
        score = m*(.75+.25*prob)
        pixel = tuple(map(int, np.unravel_index(score.argmax(), score.shape)))
        yield label, float(score[pixel]), d, pixel


def choose_control(src, preds, category, prefix, masks, maps, wheel_mode):
    if category == "Kettle":
        return propose(src, preds, category, prefix, masks, maps, wheel_mode)
    if category != "Lighter":
        return None
    proposals = []
    for d, heat in maps.items():
        if d not in prefix or heat.shape != (24, 24) or not np.isfinite(heat).all():
            raise ValueError("Unobserved view or invalid heat map")
        proposals.extend(surfaces(src, d, heat))
    for kind in ("pad", "roller", "cap"):
        if kind == "roller":
            p = roller(src, preds, prefix, maps, wheel_mode)
            if p:
                return p
        for label, score, d, pixel in sorted(proposals, reverse=True):
            if label != kind:
                continue
            pose = aligned_pose(src, preds, prefix, d, pixel)
            if pose:
                return dict(distance=d, focus=pose["refined"], pixel=list(pixel), label=label, score=score)
    return None
