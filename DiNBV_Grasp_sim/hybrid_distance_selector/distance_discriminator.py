from typing import Dict, Tuple

import torch
import torch.nn as nn


class DistanceDiscriminator(nn.Module):
    def __init__(self, input_dim: int = 1035,
                 hidden_dims: Tuple[int, ...] = (256, 128, 64),
                 num_heads: int = 4, dropout: float = 0.2, use_attention: bool = True):
        super().__init__()
        if input_dim != 1035:
            raise ValueError("The discriminator requires a 1035D input feature")
        if hidden_dims[0] % num_heads != 0:
            raise ValueError("hidden_dims[0] must be divisible by num_heads")

        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.num_heads = num_heads
        self.dropout = dropout
        self.use_attention = use_attention
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dims[0],
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        ) if use_attention else None
        layers = []
        for input_size, output_size in zip(hidden_dims[:-1], hidden_dims[1:]):
            layers.extend([
                nn.Linear(input_size, output_size),
                nn.LayerNorm(output_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
        self.hidden_layers = nn.Sequential(*layers)
        self.output_layer = nn.Sequential(nn.Linear(hidden_dims[-1], 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.dim() != 3 or x.size(1) != 1 or x.size(2) != self.input_dim:
            raise ValueError(
                "Expected [batch, %d] or [batch, 1, %d], got %s"
                % (self.input_dim, self.input_dim, tuple(x.shape))
            )
        x = self.input_layer(x)
        if self.attention is not None:
            x, _ = self.attention(x, x, x)
        x = self.hidden_layers(x[:, 0, :])
        return self.output_layer(x)

    def model_config(self) -> Dict:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "num_heads": self.num_heads,
            "dropout": self.dropout,
            "use_attention": self.use_attention,
        }


DistanceDiscriminatorWithCategory = DistanceDiscriminator


class TrainableProjectedDistanceDiscriminator(nn.Module):
    def __init__(self, head_config=None, projection_seed=0):
        super().__init__()
        self.input_dim = 1291
        self.expects_raw_visual = True
        self.projection_seed = int(projection_seed)
        config = dict(head_config or {})
        config.setdefault("use_attention", False)
        self.head = DistanceDiscriminator(**config)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.projection_seed)
            # Match DINOv3BaseFeatureExtractor, including the Linear constructor's RNG draw.
            self.projection = nn.Linear(768, 512, bias=False)
            nn.init.orthogonal_(self.projection.weight)

    def forward(self, x):
        if x.dim() == 3 and x.size(1) == 1:
            x = x[:, 0, :]
        if x.dim() != 2 or x.size(-1) != self.input_dim:
            raise ValueError("Expected true raw 768D RGB plus 523D depth/distance/category features")
        visual = self.projection(x[:, :768])
        return self.head(torch.cat([visual, x[:, 768:]], dim=-1))

    def model_config(self):
        return {
            "model_type": "trainable_projection",
            "head_config": self.head.model_config(),
            "projection_seed": self.projection_seed,
        }


def load_distance_discriminator(path: str, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        config = checkpoint.get("model_config", {
            "input_dim": checkpoint.get("input_dim", 1035),
            "hidden_dims": (256, 128, 64),
            "num_heads": 4,
            "dropout": 0.2,
        })
    else:
        state_dict = checkpoint
        config = {}
    if isinstance(config, dict) and config.get("model_type") == "trainable_projection":
        model = TrainableProjectedDistanceDiscriminator(
            head_config=config.get("head_config"),
            projection_seed=config.get("projection_seed", 0),
        )
    else:
        model = DistanceDiscriminator(**config)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, checkpoint
