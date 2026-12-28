import re
import cv2
import numpy as np
from contact_ranker import feasible, read
from prediction_formats import _direction, manipllm_contact, validate_manipllm_prediction


def unproject(depth, md, rows, cols):
    """Coordinates in the camera's forward, left, up basis, in metres."""
    near, far = md["near"], md["far"]
    k = md["camera_matrix"]
    z = near*far/(far+depth[rows, cols].astype(float)*(near-far))
    return np.stack([z, z*(k[0][2]-cols)/k[0][0], z*(k[1][2]-rows)/k[1][1]], axis=-1)


def normal_at(depth, md, point):
    r, c = point
    rr, cc = np.mgrid[max(0,r-5):min(len(depth),r+6), max(0,c-5):min(depth.shape[1],c+6)]
    valid = (depth[rr, cc] >= 0) & (depth[rr, cc] < 1)
    cloud = unproject(depth, md, rr[valid], cc[valid])
    center = unproject(depth, md, r, c)
    cloud = cloud[np.linalg.norm(cloud-center, axis=1) < max(.012, .016*center[0])]
    if len(cloud) < 12:
        return None
    _, s, axes = np.linalg.svd(cloud-cloud.mean(0), full_matrices=False)
    if s[1] < 1e-6 or s[2] > .45*s[1]:
        return None
    axis = axes[-1]
    return axis if axis @ center >= 0 else -axis


def action(pred, point, normal=None):
    """Preserve the ManipLLM gripper roll; optionally blend its axis with the depth normal."""
    text = re.sub(r"\(\s*-?\d+\s*,\s*-?\d+\s*\)", "(%d, %d)" % tuple(point), pred, count=1)
    if normal is not None:
        u = np.asarray(_direction(pred, r"gripper\s+up"))
        f = np.asarray(_direction(pred, r"gripper\s+forward"))
        u /= np.linalg.norm(u)
        if u @ normal < 0:
            u = -u
        axis = .35*u + .65*normal
        axis /= np.linalg.norm(axis)
        f -= axis*(f @ axis)
        if np.linalg.norm(f) > .05:
            a = np.rint(50*axis).astype(int).tolist()
            b = np.rint(50*f/np.linalg.norm(f)).astype(int).tolist()
            text = ("The contact point is (%d, %d), the gripper up direction is %s "
                    "the gripper forward direction is %s" % (*point, a, b))
    validate_manipllm_prediction(text)
    if manipllm_contact(text) != tuple(point):
        raise ValueError("Contact replacement failed")
    return text


def interior(mask, depth):
    valid = mask & (depth >= 0) & (depth < 1)
    if valid.sum() < max(8, mask.sum()*.35):
        return None
    field = cv2.distanceTransform(np.pad(valid.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    r, c = np.unravel_index(field.argmax(), field.shape)
    return (int(r), int(c)), float(field[r, c])


def candidates(root, scene, path, observed, reference, prediction_dir=None):
    src = root/"data"/scene
    prediction_dir = prediction_dir or root/"predictions"/scene
    with np.load(path) as f:
        ds, scores, query, packed = (f[key] for key in ("distance", "score", "query", "masks"))
    results = []
    for d in observed:
        ids = np.flatnonzero(ds == d)
        if not len(ids):
            continue
        depth = np.load(src/("camera_depth_dist%.3fm.npy" % d))
        md = read(src/("camera_metadata_dist%.3fm.json" % d))
        pred = read(prediction_dir/("pred_dist%.3f.json" % d))
        if md["dist"] != d or depth.shape != (336, 336):
            raise ValueError("Camera geometry mismatch")
        try:
            validate_manipllm_prediction(pred)
        except ValueError:
            continue
        for i in ids:
            mask = np.unpackbits(packed[i]).reshape(depth.shape).astype(bool)
            pos = interior(mask, depth)
            if pos is None:
                continue
            point, radius = pos
            xyz = unproject(depth, md, *point) - [d, 0, 0]
            gap = float(np.linalg.norm(xyz-reference)) if reference is not None else 1.
            proposal = action(pred, point)
            if not feasible(depth, proposal):
                continue
            corrected = action(pred, point, normal_at(depth, md, point))
            if not feasible(depth, corrected):
                corrected = proposal
            # Prefer a reliable semantic prediction with some clearance from part boundaries.
            quality = float(scores[i]) * (.65+.35*min(1., radius/5))
            results.append(dict(distance=d, pixel=point, query=int(query[i]), score=float(scores[i]),
                                quality=quality, gap=gap, point=proposal, normal=corrected))
    return max(results, key=lambda r: r["quality"], default=None)
