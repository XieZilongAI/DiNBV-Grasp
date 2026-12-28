from pathlib import Path
import numpy as np
from policy_sources import compatible
import torch
from action_ranker import predict, sensors, sha
from contact_ranker import read


def load_model(folder, digest):
    cfg = read(folder/"model.json")
    if (cfg["split_sha256"] != digest or cfg["weights"] != sha(folder/"heads.pt")
            or not compatible("action_ranker.py", cfg["code"])):
        raise ValueError("Incorrect ranker or split")
    models = torch.load(folder/"heads.pt", map_location="cpu", weights_only=True)
    return cfg, models


def shortlist(x, patches, coef, tau, total):

    good = np.flatnonzero(x[:, 0] > 0)
    if len(x) > total or not len(x) or (not len(good) and len(x) < total):
        raise ValueError("Invalid observation count")
    if not len(good):
        return good, np.zeros(len(x))
    z = patches @ coef
    q = np.where(x[:, 0] > 0, 1/(1+np.exp(-np.clip(3*(z-z[good[0]]), -10, 10))), 0.)
    if (q[:-1] >= tau).any() or (len(x) < total and q[-1] < tau):
        raise ValueError("Inconsistent stopping time")
    return good[np.argsort(-q[good], kind="stable")[:20]], q


def semantic_votes(src, masks, prefix, xyz):
    """Reproject the candidates into earlier SAM views on the same fixed orbit."""
    with np.load(masks) as f:
        ds, scores, packed = f["distance"], f["score"], f["masks"]
    votes = []
    for d in prefix:
        ids = np.flatnonzero(ds == d)
        if not len(ids):
            continue
        md = read(src/("camera_metadata_dist%.3fm.json" % d))
        dep = np.load(src/("camera_depth_dist%.3fm.npy" % d))
        k = md["camera_matrix"]
        z = xyz[:, 0]+d
        c = np.rint(k[0][2]-xyz[:, 1]*k[0][0]/np.maximum(z, .001)).astype(int)
        r = np.rint(k[1][2]-xyz[:, 2]*k[1][1]/np.maximum(z, .001)).astype(int)
        keep = (r >= 0) & (c >= 0) & (r < dep.shape[0]) & (c < dep.shape[1]) & (z > md["near"])
        r, c = r.clip(0, dep.shape[0]-1), c.clip(0, dep.shape[1]-1)
        near, far = md["near"], md["far"]
        raw = dep[r, c].astype(float)
        measured = near*far/(far+raw*(near-far))
        keep &= (raw >= 0) & (raw < 1) & (abs(z-measured) < .015+.005*z)
        # Read packed mask values only at projected pixels.
        pos = r*dep.shape[1]+c
        support = (packed[ids[:, None], pos//8] >> (7-pos%8)) & 1
        votes.append((support*scores[ids, None]).max(0)*keep)
    return np.max(votes, axis=0) if votes else np.zeros(len(xyz))


def candidates(src, masks, prefix, x, patches, coef, tau, models, total):
    ids, q = shortlist(x, patches, coef, tau, total)
    if not len(ids):
        return []
    prob = predict(models, sensors(x, patches)[ids])
    vote = semantic_votes(src, masks, prefix, x[ids, 7:10])
    output = []
    for k, idx in enumerate(ids):
        output.append(dict(idx=int(idx), distance=prefix[idx], local=float(q[idx]),
                           contact=float(prob[k, 0]), motion=float(prob[k, 1]),
                           success=float(prob[k, 2]), semantic=float(vote[k])))
    return output


def score(a, method):
    multi = .5*a["success"]+.25*(a["contact"]+a["motion"])
    if method == "multi":
        return multi
    if method == "fusion":
        return .65*multi+.35*a["local"]
    if method == "semantic":
        return .5*multi+.25*(a["semantic"]+a["local"])
    return a[method]


def select(items, method):
    return max(items, key=lambda a:score(a, method), default=None)


def decide(items, policy, quality, mode):
    a = select(items, policy["method"])
    if not a or quality > policy["max_quality"] or score(a, policy["method"]) < policy["minimum"]:
        return None
    if policy["scope"] != "all" and policy["scope"] != mode:
        return None
    return a


def hashlib_array(coef):
    import hashlib
    return hashlib.sha256(coef.tobytes()).hexdigest()
