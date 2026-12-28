import numpy as np


def add_patch_scores(scores, x, patches, heads):
    valid = x[:, :, 0] > 0
    for key, coef in heads["patch"].items():
        logits = patches @ coef
        # A constant per scene reference keeps scores causal and comparable.
        idx = valid.argmax(1)
        ref = logits[np.arange(len(idx)), idx, None]
        scores[key] = 1/(1+np.exp(-np.clip(3*(logits-ref), -10., 10.)))
    scores["local"] = .5 * (scores["part"] + scores["effort"])
    for key in ("part", "effort", "local"):
        scores[key+"_geometry"] = .5 * (scores[key] + scores["motion_pair"])
        scores[key+"_support"] = .5 * (scores[key] + scores["contact_pair"])
