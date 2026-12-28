import cv2
import numpy as np


def field_contact(src, descriptors, head):
    best = None
    for d, x in descriptors.items():
        dep = np.load(src/("camera_depth_dist%.3fm.npy" % d))
        valid = (dep >= 0) & (dep < 1)
        x = x/np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        p = x @ head[:-1] + head[-1]
        # DINOv3 centres are at half-patch offsets, matching INTER_LINEAR.
        field = cv2.resize(p, dep.shape[::-1], interpolation=cv2.INTER_LINEAR)
        interior = valid & (field > .5)
        if not interior.any():
            continue
        margin = cv2.distanceTransform(np.pad(interior.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        strength = np.minimum(field, 1.05) * np.minimum(1., margin/4)**.18
        pixel = np.unravel_index(strength.argmax(), dep.shape)
        if best is None or strength[pixel] > best[0]:
            best = float(strength[pixel]), d, tuple(map(int, pixel))
    return best[1:] if best and best[0] >= .6 else None
