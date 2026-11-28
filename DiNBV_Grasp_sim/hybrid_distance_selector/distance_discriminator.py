from typing import Dict, Tuple

import torch
import torch.nn as nn


class DistanceDiscriminator(nn.Module):
    def __init__(self, input_dim: int = 1035,
                 hidden_dims: Tuple[int, ...] = (256, 128, 64),
                 num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        if input_dim != 1035:
            raise ValueError("The paper configuration requires a 1035D input feature")
        if hidden_dims[0] % num_heads != 0:
            raise ValueError("hidden_dims[0] must be divisible by num_heads")

        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.num_heads = num_heads
        self.dropout = dropout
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
        )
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
        attention_output, _ = self.attention(x, x, x)
        x = self.hidden_layers(attention_output[:, 0, :])
        return self.output_layer(x)

    def model_config(self) -> Dict:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "num_heads": self.num_heads,
            "dropout": self.dropout,
        }


DistanceDiscriminatorWithCategory = DistanceDiscriminator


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
    model = DistanceDiscriminator(**config)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, checkpoint
