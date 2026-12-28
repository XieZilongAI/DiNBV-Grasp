"""Contact proposals for small controls and handles. Only reads observed RGB-D and model predictions."""
import cv2
import numpy as np
from PIL import Image

from contact_ranker import feasible, read
from focus_views import PROMPTS
from pull_refine import aligned_pose
from semantic_pull import unproject
from wheel_pull import wheel_pose


def margin(mask):
    return cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


def raised_control(src, d, dep, valid, saliency, support):
    """Locate a raised wheel, button or cap on top of a hand-held tool."""
    md = read(src/("camera_metadata_dist%.3fm.json" % d))
    r, c = np.nonzero(valid)
    if len(r) < 64 or r.min() < 3:
        return None
    h = unproject(dep, md, r, c) @ np.asarray(md["mat44"])[2, :3]
    lo, hi = np.percentile(h, [.2, 99.8])
    height = np.zeros_like(dep, dtype=np.float32)
    height[r, c] = np.clip((h-lo)/max(hi-lo, .01), 0, 1)
    # A spark wheel typically has a contrasting, ridged surface. A broad,

    with Image.open(src/("camera_rgb_dist%.3fm.png" % d)) as im:
        gray = np.asarray(im.convert("L"), np.float32)/255.
    blur = lambda z: cv2.GaussianBlur(z.astype(np.float32), (0, 0), 5)
    contrast = np.clip(blur(gray*valid)/np.maximum(blur(valid), .001)-gray, 0, .45)
    high = valid & (height > .94)
    relief = cv2.GaussianBlur(contrast, (5, 5), 1)
    m = margin(high)
    score = (np.exp(24*(height-1)) * np.minimum(1., m/5)**.4 *
             (1+3*relief) * (.85+.3*saliency) * (1+support))
    return score


def propose(src, preds, category, prefix, masks, maps, wheel_mode):
    if category not in PROMPTS:
        return None
    with np.load(masks) as f:
        distances, scores, queries, packed = [f[k] for k in ("distance", "score", "query", "masks")]
    if not set(distances).issubset(prefix) or not set(maps).issubset(prefix):
        raise ValueError("Unobserved input")
    options = []
    for d, heat in maps.items():
        if heat.shape != (24, 24) or not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1:
            raise ValueError("Invalid adapter output")
        dep = np.load(src/("camera_depth_dist%.3fm.npy" % d))
        valid = (dep >= 0) & (dep < 1)
        saliency = cv2.resize(heat, dep.shape[::-1], interpolation=cv2.INTER_LINEAR)
        support = np.zeros_like(saliency)
        for i in np.flatnonzero(distances == d):
            mask = np.unpackbits(packed[i]).reshape(dep.shape).astype(bool)
            area = mask & valid
            if area.sum() < max(8, .35*mask.sum()):
                continue
            text = PROMPTS[category][int(queries[i])]
            if category == "Lighter":
                if area.sum() < .25*valid.sum():
                    support[area] = np.maximum(support[area], scores[i])
                continue
            # Avoid masks spanning the whole object. Prefer graspable
            # interior pixels on the predicted movable surface.
            if area.sum() > .55*valid.sum() or scores[i] < .1:
                continue
            m = margin(area)
            score = scores[i] * (.5+.5*saliency) * np.minimum(m/5, 1.)**.45
            pixel = tuple(map(int, np.unravel_index(score.argmax(), score.shape)))
            options.append((float(score[pixel]), d, pixel, text))
        if category == "Lighter":
            field = raised_control(src, d, dep, valid, saliency, support)
            if field is not None and field.max() > 0:
                pixel = tuple(map(int, np.unravel_index(field.argmax(), field.shape)))
                options.append((float(field[pixel]), d, pixel, "raised control"))
    for value, d, pixel, label in sorted(options, reverse=True):
        pose = aligned_pose(src, preds, prefix, d, pixel)
        if pose is None:
            continue
        pred = pose["refined"]
        if category in ("Cart", "Lighter", "Kettle"):
            pred = wheel_pose(src, dict(distance=d, pixel=pixel, normal=pred), wheel_mode)
        if feasible(np.load(src/("camera_depth_dist%.3fm.npy" % d)), pred):
            return dict(distance=d, focus=pred, pixel=list(pixel), label=label, score=value)
    return None
