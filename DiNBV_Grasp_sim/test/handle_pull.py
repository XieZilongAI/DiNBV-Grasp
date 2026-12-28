"""Select an accessible articulated end, narrow grip or door rail from RGB-D."""
import numpy as np
from PIL import Image

from contact_ranker import feasible, read
from focus_pull import margin
from handle_views import QUERIES
from pull_refine import aligned_pose
from semantic_pull import unproject
from wheel_pull import wheel_pose


def elevation(depth, md, valid, bounds=None):
    r, c = np.nonzero(valid)
    vertical = np.asarray(md["mat44"])[2]
    h = unproject(depth, md, r, c) @ vertical[:3] + vertical[3]
    low, high = np.percentile(h, [.1, 99.9]) if bounds is None else bounds
    out = np.zeros_like(depth)
    out[r, c] = np.clip((h-low)/max(.01, high-low), 0, 1)
    return out, (low, high)


def kettle(area, valid, rgb, height, q, confidence):
    r, c = np.nonzero(area)
    y, x = np.nonzero(valid)
    size = area.sum()/valid.sum()
    if size > .16:
        return
    if height[area].mean() > .965:
        return
    if q > 2 or confidence < .09 or height[area].mean() < .36:
        return
    # Reject compact knobs and low-contrast protrusions continuous with the body.
    body = np.median(rgb[valid], axis=0)
    contrast = np.linalg.norm(rgb-body, axis=2)
    grip = area & (contrast > 60) & (rgb.max(2) < body.max()-25)
    if grip.sum() < max(12, .32*len(r)):
        return
    span = max(np.ptp(c), np.ptp(r))
    if span < .17*max(np.ptp(y), np.ptp(x)) or span**2 < 1.65*len(r):
        return
    label = "wire" if span**2 > 5*len(r) else "grip"
    yield label, grip, confidence*(1.5 if q == 1 else 1.)


def steer_roller(src, preds, prefix, part):
    if not part or part["label"] != "roller":
        return None
    d, pixel = part["distance"], tuple(part["pixel"])
    pose = aligned_pose(src, preds, prefix, d, pixel)
    if pose:
        pred = wheel_pose(src, dict(distance=d, pixel=pixel, normal=pose["refined"]), "roll")
        if feasible(np.load(src/("camera_depth_dist%.3fm.npy" % d)), pred):
            return dict(part, focus=pred)
    return None


def regions(category, area, valid, rgb, h, q, confidence, semantic):
    if category == "Kettle":
        yield from kettle(area, valid, rgb, h, q, confidence)
    elif category == "Lamp":
        # On a folding arm the suspended head can hang below its pedestal.
        # Leave compact upright shades to the general semantic policy.
        if (q < 3 and np.median(h[valid]) < .5 and h[area].mean() < .23
                and area.sum() > .18*valid.sum()):
            yield "pendant", area & (h < .24), confidence
    elif category == "Refrigerator" and semantic and semantic["quality"] < .65:
        r, c = np.nonzero(area)
        if q in (0, 1) and confidence >= .14 and np.ptp(r) > 3*max(1, np.ptp(c)):
            yield "rail", area & (h > .3) & (h < .85), confidence


def choose_handle(src, preds, category, prefix, masks, semantic):
    if category not in ("Lamp", "Kettle", "Refrigerator"):
        return None
    with np.load(masks) as f:
        ds, scores, queries, packed = [f[k] for k in ("distance", "score", "query", "masks")]
    if (not set(ds).issubset(prefix) or not set(ds).issubset((6., 4., 2.5))
            or not len(ds) == len(scores) == len(queries) == len(packed)
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or np.any((queries < 0) | (queries >= len(QUERIES[category])))):
        raise ValueError("Invalid masks or unobserved view")
    options = []
    bounds = None
    if category == "Refrigerator" and 4. not in prefix:
        return None
    for d in sorted(set(ds), reverse=True):
        dep = np.load(src/("camera_depth_dist%.3fm.npy" % d))
        valid = (dep >= 0) & (dep < 1)
        if valid.sum() < 64:
            continue
        md = read(src/("camera_metadata_dist%.3fm.json" % d))
        if dep.shape != (336, 336) or md["dist"] != d:
            raise ValueError("Wrong camera")
        h, bounds = elevation(dep, md, valid, bounds if category == "Lamp" else None)
        with Image.open(src/("camera_rgb_dist%.3fm.png" % d)) as image:
            rgb = np.asarray(image.convert("RGB"))
        for i in np.flatnonzero(ds == d):
            mask = np.unpackbits(packed[i]).reshape(dep.shape).astype(bool)
            area = mask & valid
            if area.sum() < max(10, .5*mask.sum()):
                continue
            for label, region, weight in regions(category, area, valid, rgb, h, queries[i],
                                                  scores[i], semantic):
                field = margin(region)
                if field.max() < 1.4:
                    continue
                # Keep clear of clipped mask edges and prefer a thick interior.
                field[:6] = field[-6:] = field[:, :6] = field[:, -6:] = 0
                if label == "rail":
                    field *= 1.-abs(h-.6)
                if label == "wire":
                    field *= np.exp(4*(h-.5))
                pixel = tuple(map(int, np.unravel_index(field.argmax(), dep.shape)))
                if field[pixel] > 1.:
                    value = float(np.sqrt(weight)*min(6., field[pixel])**.7)
                    options.append((value, float(d), pixel, label))
    for value, d, pixel, label in sorted(options, reverse=True):
        pose = aligned_pose(src, preds, prefix, d, pixel)
        if not pose:
            continue
        pred = pose["refined"]
        if label in ("grip", "pendant", "wire"):
            pred = wheel_pose(src, dict(distance=d, pixel=pixel, normal=pred), "lift")
        if feasible(np.load(src/("camera_depth_dist%.3fm.npy" % d)), pred):
            return dict(distance=d, focus=pred, pixel=list(pixel), label=label, score=value)
    return None
