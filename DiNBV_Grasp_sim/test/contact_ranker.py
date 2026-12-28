import json
import numpy as np
from prediction_formats import manipllm_contact, validate_manipllm_prediction, _direction


def read(path):
    return json.loads(path.read_text())


def feasible(depth, prediction):
    """Reject invalid pixels or degenerate axes without using simulator masks."""
    try:
        validate_manipllm_prediction(prediction, depth.shape)
        pixel = manipllm_contact(prediction, depth.shape)
        up = np.asarray(_direction(prediction, r"gripper\s+up"))
        forward = np.asarray(_direction(prediction, r"gripper\s+forward"))
    except (ValueError, TypeError):
        return False
    u, f = up / np.linalg.norm(up), forward / np.linalg.norm(forward)
    return bool(0 <= depth[pixel] < 1 and abs(u @ f) < .999)


def proposal_features(depth, metadata, prediction, feature):
    """No simulation state, segmentation or execution outcome is available here."""
    dist = float(metadata["dist"])
    h, w = depth.shape
    if (h, w) != (metadata["height"], metadata["width"]) or feature.shape != (1035,):
        raise ValueError("Unexpected sensor or encoder dimensions")
    valid = np.isfinite(depth) & (depth >= 0) & (depth < 1)
    try:
        validate_manipllm_prediction(prediction, (h, w))
        r, c = manipllm_contact(prediction, (h, w))
        up = np.asarray(_direction(prediction, r"gripper\s+up"))
        forward = np.asarray(_direction(prediction, r"gripper\s+forward"))
    except (ValueError, TypeError):
        return np.zeros(51, dtype=np.float32)
    near, far = metadata["near"], metadata["far"]
    fx = metadata["camera_matrix"][0][0]
    fy = metadata["camera_matrix"][1][1]
    cx = metadata["camera_matrix"][0][2]
    cy = metadata["camera_matrix"][1][2]
    z = near * far / (far + depth[r, c] * (near - far)) if valid[r, c] else 0.
    yy, xx = (r - cy) / fy, (c - cx) / fx
    tip = np.array([z - dist, -xx * z, -yy * z])
    u = up / np.linalg.norm(up)
    f = forward / np.linalg.norm(forward)
    ray = np.array([1, -xx, -yy])
    good = feasible(depth, prediction)
    values = [float(good), dist, z, r/h, c/w, min(r, c, h-1-r, w-1-c)/h,
              np.hypot(xx, yy), *tip, np.linalg.norm(tip), *u, *f, abs(u @ f),
              abs(ray @ u) / np.linalg.norm(ray), abs(u[0]), abs(u[1]), abs(u[2])]
    # Local support at three scales. Include edge/boundary penalties for over-close views.
    for radius in (2, 7, 20):
        sl = np.s_[max(0,r-radius):r+radius+1, max(0,c-radius):c+radius+1]
        zz = depth[sl][valid[sl]]
        if len(zz) == 0:
            values.extend([0.] * 6)
            continue
        dz = near * far / (far + zz * (near - far)) - z
        size = (2 * radius + 1) ** 2
        values.extend([len(zz)/size, np.sum(abs(dz) < .02)/size, dz.mean(),
                       dz.std(), dz.min(), dz.max()])
    values.extend(feature[512:523])
    return np.asarray(values, dtype=np.float32)


def contextual(x):
    """Compare each proposal only to earlier ones in the fixed camera frame."""
    seen = np.tri(len(x), k=-1, dtype=bool) & (x[:, 0] > 0)[None, :]
    delta = x[:, None, 7:10] - x[None, :, 7:10]
    separation = np.linalg.norm(delta, axis=2)
    alignment = np.abs(x[:, 11:14] @ x[:, 11:14].T)
    features = [x]
    for horizon in (6, 101):
        past = seen & ~np.tri(len(x), k=-horizon-1, dtype=bool)
        denom = np.maximum(1, past.sum(1))
        weight = np.exp(-separation / .06) * past
        features.append(np.column_stack((
            np.where(past, separation, 2.).min(1),
            weight.max(1), weight.sum(1)/denom,
            (weight*alignment).sum(1)/denom, (alignment*past).sum(1)/denom,
            past.sum(1)/horizon)))
    return np.column_stack(features).astype(np.float32)


def head_scores(x, heads, visual):
    scores = {}
    flat = x.reshape(-1, x.shape[-1])
    for name, model in heads.items():
        if name == "patch":
            continue
        if name.endswith("_pair"):
            logits = model.decision_function(flat).reshape(x.shape[:2])
            # Pair differences have no intercept. Reference the first valid observation.
            idx = (x[:, :, 0] > 0).argmax(1)
            ref = logits[np.arange(len(idx)), idx, None]
            scores[name] = 1/(1+np.exp(-np.clip(logits-ref, -10, 10)))
        else:
            scores[name] = model.predict_proba(flat)[:, 1].reshape(x.shape[:2])
    scores["visual"] = visual
    scores["joint"] = (scores["motion"] + scores["contact"]) * .5
    scores["pair"] = (scores["motion_pair"] + scores["contact_pair"]) * .5
    scores["combined"] = (scores["joint"] + scores["pair"]) * .5
    return scores


def rank(x, scores, cfg):
    w = cfg["visual_weight"]
    value = (1-w)*scores[cfg["head"]] + w*scores["visual"]

    score = np.where(x[:, :, 0] > 0, value, 0.)
    hit = score >= cfg["tau"]
    stop = np.where(hit.any(1), hit.argmax(1), score.shape[1]-1)
    best = np.where(np.arange(score.shape[1])[None, :] <= stop[:, None], score, -1).argmax(1)
    return best, stop+1, score[np.arange(len(best)), best]
