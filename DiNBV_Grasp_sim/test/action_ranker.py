import hashlib
import numpy as np
import torch
from torch import nn
from contact_ranker import contextual


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sensors(x, patches):
    """Exclude global depth statistics. The same 40 columns are available online."""
    if x.shape != (len(x), 51) or patches.shape != (len(x), 768) or not len(x):
        raise ValueError("Expected aligned per-frame features and local descriptors")
    history = contextual(x)[:, 51:]

    w = (x[:, :1] > 0).astype(np.float32)
    centered = patches - np.cumsum(w*patches, 0)/np.maximum(1., np.cumsum(w, 0))
    values = np.column_stack((patches, centered, x[:, 1:40], history)).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite action descriptors")
    return values


class ActionRanker(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.rgb = nn.Sequential(nn.Dropout(.35), nn.Linear(1536, 96), nn.LayerNorm(96), nn.GELU())
        self.depth = nn.Sequential(nn.Linear(size-1536, 32), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(128, 48), nn.GELU(), nn.Dropout(.25), nn.Linear(48, 3))

    def forward(self, x):
        return self.fuse(torch.cat((self.rgb(x[..., :1536]), self.depth(x[..., 1536:])), dim=-1))


@torch.no_grad()
def predict(models, data):
    x = torch.as_tensor(data, dtype=torch.float32)
    outputs = []
    for state in models:
        model = ActionRanker(x.size(-1))
        model.load_state_dict(state["weights"])
        model.eval()
        z = ((x-state["mean"])/state["scale"]).clamp(-5., 5.)
        outputs.append(model(z).sigmoid().numpy())
    return np.mean(outputs, axis=0)
