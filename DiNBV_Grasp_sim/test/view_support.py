import numpy as np


def support(x, radius):
    """Past proposals near this surface point, in a fixed approach frame."""
    valid = x[:, :, 0] > 0
    past = np.tri(x.shape[1], k=-1, dtype=bool)[None] & valid[:, None, :]
    xyz = x[:, :, 7:10]
    dr = xyz[:, :, None] - xyz[:, None, :]
    axis = x[:, :, 11:14]
    cosine = np.abs(axis @ axis.swapaxes(1, 2)).clip(0., 1.)
    weights = np.exp(-(dr*dr).sum(-1)/(2*radius**2)) * cosine**2
    return weights * past


def adjust(z, weights, gain, smoothing):
    if weights is None:
        return z
    mass = weights.sum(-1)
    confidence = mass/(1+mass)
    history = (weights @ z[:, :, None])[:, :, 0]
    return z + gain*confidence + smoothing*(history/(1+mass) - confidence*z)
