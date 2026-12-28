"""Optional post-stop candidate selection. No simulator labels or future frames."""
from pathlib import Path

import numpy as np
from policy_sources import compatible

from action_ranker import sha
from contact_ranker import read, feasible
from paired_rerank import incumbent, compare
from prediction_formats import manipllm_contact
from rerank_actions import candidates, decide, hashlib_array, load_model


def choose_action(run, sweep, src, masks, source, trace, row, mode, tokens):
    prefix = [r["distance"] for r in trace]
    if not prefix or prefix != source["steps"][:len(prefix)] or source["scene"] != row["scene"]:
        raise ValueError("Mismatched sweep")
    digest = source["split_sha256"]
    cfg = read(run/"model/model.json")
    if row["scene"].split("_")[1] in cfg["categories"]:
        return None
    cfg, heads = load_model(run/"model", digest)
    base = read(run/"validation/policy.json")
    pair = read(run/"pairval/policy.json")
    with np.load(sweep/"prefix.npz") as data:
        x, z, ds, coef = (data[k] for k in ("features", "patches", "distances", "coef"))
    identity = base["identity"]
    if (cfg["pilot"] or base["pilot"] or cfg["grid"] != source["steps"]
            or ds.tolist() != prefix or len(x) != len(prefix) or len(z) != len(prefix)
            or not compatible("rerank_actions.py", identity["code"])
            or identity["model"] != sha(run/"model/model.json")
            or identity["base"] != hashlib_array(coef) or identity["split"] != digest
            or identity["tau"] != source["tau"] or pair["identity"]["split"] != digest
            or pair["identity"]["base"] != sha(run/"validation/policy.json")
            or not compatible("paired_rerank.py", pair["identity"]["code"])):
        raise ValueError("Policy does not match the observed prefix or model")
    items = candidates(src, masks, prefix, x, z, coef, source["tau"], heads, len(cfg["grid"]))
    if not items:
        return None
    if items[0]["distance"] != trace[-1]["best"] or abs(items[0]["local"]-trace[-1]["score"]) > 1e-5:
        raise ValueError("Original selection differs")
    a = decide(items, base["chosen"], row["quality"], mode)
    if mode in ("normal", "refined"):
        old = incumbent(src, row["part"], mode, prefix, tokens, x, z, heads, coef)
        a = compare(items, old, pair["chosen"])
    if a is None:
        return None
    d = a["distance"]
    pred = read(sweep/("pred_dist%.3f.json" % d))
    depth = np.load(src/("camera_depth_dist%.3fm.npy" % d))
    if (not feasible(depth, pred)
            or not np.allclose(np.array(manipllm_contact(pred))/336, x[a["idx"], 3:5], atol=1e-6)):
        raise ValueError("Ranked pose does not match sensor input")
    return dict(distance=d, reranked=pred)
