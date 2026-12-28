import numpy as np
import torch
from action_ranker import predict, sensors
from contact_ranker import proposal_features, read
from prediction_formats import manipllm_contact
from rerank_actions import score, select


def descriptor(tokens, pixel):
    if tokens.shape != (16, 16, 768):
        raise ValueError("Expected full DINOv3 grid")
    coords = (torch.tensor(pixel[::-1], dtype=torch.float32)+.5)/168-1
    grid = torch.from_numpy(tokens.astype(np.float32)).permute(2, 0, 1)[None]
    return torch.nn.functional.grid_sample(grid, coords.view(1, 1, 1, 2),
        align_corners=False, padding_mode="border")[0, :, 0, 0].numpy()


def incumbent(src, part, mode, prefix, tokens, x, z, models, coef):
    d = part["distance"]
    if d not in prefix:
        raise ValueError("Unobserved incumbent")
    if d not in tokens:
        return None
    i = prefix.index(d)
    pred = part[mode]
    feat = proposal_features(np.load(src/("camera_depth_dist%.3fm.npy" % d)),
          read(src/("camera_metadata_dist%.3fm.json" % d)), pred, np.zeros(1035, np.float32))
    if not feat[0]:
        raise ValueError("Unusable incumbent")
    patch = descriptor(tokens[d], manipllm_contact(pred))
    # Compare both actions with identical preceding context.
    inputs = sensors(np.vstack((x[:i], feat)), np.vstack((z[:i], patch)))
    prob = predict(models, inputs[-1:])[0]
    ref = z[np.flatnonzero(x[:, 0])[0]]
    q = 1/(1+np.exp(-np.clip(3*((patch-ref) @ coef), -10, 10)))
    return dict(contact=float(prob[0]), motion=float(prob[1]), success=float(prob[2]), local=float(q))


def compare(items, original, rule):
    if not items or original is None or rule["method"] == "keep":
        return None
    method = rule["method"]
    candidate = select(items, method)
    if score(candidate, method)-score(original, method) > rule["margin"]:
        return candidate
    return None
