"""Detect the fine ridges on a small roller, without targeting smooth caps."""
import cv2
import numpy as np
from PIL import Image

from contact_ranker import feasible
from focus_pull import margin
from pull_refine import aligned_pose
from wheel_pull import wheel_pose


def ridges(rgb, valid):
    """Measure repeated changes of gradient sign, rejecting isolated silhouette edges."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    texture = np.zeros_like(gray)
    for axis in (0, 1):
        left, right = [np.roll(gray, offset, axis)-gray for offset in (-1, 1)]
        reversal = (left*right > 0) & (np.maximum(abs(left), abs(right)) < 45)
        texture += np.minimum(np.minimum(abs(left), abs(right))/6., 1.) * reversal
    # Suppress highlights, shadows in narrow gaps and high-chroma painted parts.
    dark = (rgb.max(2) < 150) & (rgb.max(2) > 32) & (np.ptp(rgb, axis=2) < 36)
    interior = (margin(valid) > 1.5) & dark
    texture *= interior
    local = cv2.GaussianBlur(texture, (9, 9), 1.8)
    return local * np.minimum(1., margin(interior)/3.)


def roller(src, preds, prefix, maps, wheel_mode):
    options = []
    for d, heat in maps.items():
        if d not in prefix or heat.shape != (24, 24) or not np.isfinite(heat).all():
            raise ValueError("Invalid observed maps")
        dep = np.load(src/("camera_depth_dist%.3fm.npy" % d))
        valid = (dep >= 0) & (dep < 1)
        rows = np.nonzero(valid)[0]
        if len(rows) < 64 or rows.min() < 2:
            continue
        with Image.open(src/("camera_rgb_dist%.3fm.png" % d)) as im:
            rgb = np.asarray(im.convert("RGB"))
        response = ridges(rgb, valid)
        response[int(rows.min()+.36*np.ptp(rows)):] = 0
        prob = cv2.resize(heat, dep.shape[::-1], interpolation=cv2.INTER_LINEAR)
        score = response*(.75+.25*prob)
        pixel = tuple(map(int, np.unravel_index(score.argmax(), score.shape)))
        if response[pixel] >= .08:
            options.append((float(score[pixel]), d, pixel))
    for value, d, pixel in sorted(options, reverse=True):
        pose = aligned_pose(src, preds, prefix, d, pixel)
        if not pose:
            continue
        pred = wheel_pose(src, dict(distance=d, pixel=pixel, normal=pose["refined"]), wheel_mode)
        if feasible(np.load(src/("camera_depth_dist%.3fm.npy" % d)), pred):
            return dict(distance=d, focus=pred, pixel=list(pixel), label="roller", score=value)
    return None


def specialist(src, preds, category, prefix, masks, maps, wheel_mode):
    if category == "Lighter":
        return roller(src, preds, prefix, maps, wheel_mode)
    if category == "Kettle":
        from focus_pull import propose
        return propose(src, preds, category, prefix, masks, maps, wheel_mode)
    return None
