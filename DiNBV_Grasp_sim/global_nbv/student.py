import os
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from hybrid_distance_selector.category_encoding import text_to_clip_embedding
from hybrid_distance_selector.feature_extractor import DINOv3BaseFeatureExtractor


class SemanticScoringHead(nn.Module):
    def __init__(self, hidden_dims=(256, 64), dropout=0.1):
        super().__init__()
        layers = []
        input_dim = 1024
        for output_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, output_dim), nn.ReLU(), nn.Dropout(dropout)
            ])
            input_dim = output_dim
        layers.append(nn.Linear(input_dim, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, features):
        return self.network(features).squeeze(-1)


class SemanticViewStudent:
    def __init__(self, device="cuda", model_name="vit_base_patch16_dinov3.lvd1689m",
                 clip_pretrained="laion2b_s34b_b79k", checkpoint=None):
        self.device = torch.device(device)
        self.model_name = model_name
        self.clip_pretrained = clip_pretrained
        self.visual_encoder = DINOv3BaseFeatureExtractor(
            device=device, model_name=model_name
        )
        self.head = SemanticScoringHead().to(self.device)
        self._text_cache = {}
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location="cpu")
            if state.get("model_name") != model_name:
                raise ValueError("Checkpoint and runtime DINOv3 backbones differ")
            if state.get("clip_pretrained") != clip_pretrained:
                raise ValueError("Checkpoint and runtime CLIP weights differ")
            self.head.load_state_dict(state["head_state_dict"])
        self.head.eval()

    def features(self, image, target_instruction):
        visual = self.visual_encoder.extract_visual_features(image)
        if target_instruction not in self._text_cache:
            self._text_cache[target_instruction] = text_to_clip_embedding(
                target_instruction, device=str(self.device),
                pretrained=self.clip_pretrained,
            )
        return np.concatenate([visual, self._text_cache[target_instruction]]).astype(np.float32)

    def score(self, image, target_instruction):
        features = torch.as_tensor(
            self.features(image, target_instruction),
            dtype=torch.float32, device=self.device,
        ).unsqueeze(0)
        self.head.eval()
        with torch.no_grad():
            return float(self.head(features).item())

    def score_batch(self, images: Sequence[np.ndarray], target_instruction):
        return [self.score(image, target_instruction) for image in images]

    def save(self, path, metadata=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "head_state_dict": self.head.state_dict(),
            "model_name": self.model_name,
            "clip_pretrained": self.clip_pretrained,
            "input_dim": 1024,
            "loss": "mean_squared_error",
            "training_metadata": metadata or {},
        }, path)
