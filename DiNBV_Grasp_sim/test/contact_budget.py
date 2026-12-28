import numpy as np


def policy(distances, budget):
    if budget < 2 or budget > len(distances):
        raise ValueError("Invalid budget")
    return np.linspace(0, len(distances)-1, budget).round().astype(int)


def select(logits, valid, tau):
    """A trajectory with no feasible proposal abstains and counts as a miss."""
    ref = logits[np.arange(len(valid)), valid.argmax(1), None]
    scores = np.where(valid, 1/(1+np.exp(-np.clip(3*(logits-ref), -10, 10))), 0.)
    stop = scores >= tau
    last = np.where(stop.any(1), stop.argmax(1), logits.shape[1]-1)
    best = np.where(np.arange(logits.shape[1]) <= last[:, None], scores, -1.).argmax(1)
    return best, last+1, scores[np.arange(len(best)), best]
