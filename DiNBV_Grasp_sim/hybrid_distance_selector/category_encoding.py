from typing import Iterable

import numpy as np


_CLIP_DIM = 512
_clip_model = None
_clip_tokenizer = None
_clip_key = None


def _get_clip(model_name="ViT-B-32", pretrained="laion2b_s34b_b79k", device="cuda"):
    global _clip_model, _clip_tokenizer, _clip_key
    import torch
    import open_clip

    key = (model_name, pretrained, str(device))
    if _clip_model is None or _clip_key != key:
        model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        _clip_model = model.to(device).eval()
        _clip_tokenizer = open_clip.get_tokenizer(model_name)
        _clip_key = key
    return _clip_model, _clip_tokenizer


def get_clip_embedding_dim():
    return _CLIP_DIM


def text_to_clip_embedding_batch(texts: Iterable[str], device="cuda",
                                 model_name="ViT-B-32",
                                 pretrained="laion2b_s34b_b79k"):
    import torch

    texts = list(texts)
    if not texts:
        return np.empty((0, _CLIP_DIM), dtype=np.float32)
    model, tokenizer = _get_clip(model_name, pretrained, device)
    with torch.no_grad():
        tokens = tokenizer(texts).to(device)
        embedding = model.encode_text(tokens)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return embedding.float().cpu().numpy().astype(np.float32)


def text_to_clip_embedding(text: str, device="cuda", model_name="ViT-B-32",
                           pretrained="laion2b_s34b_b79k"):
    if not text or not text.strip():
        raise ValueError("Text for CLIP encoding must not be empty")
    return text_to_clip_embedding_batch(
        [text], device, model_name, pretrained
    )[0]


def category_to_clip_embedding(category: str, device="cuda",
                               model_name="ViT-B-32",
                               pretrained="laion2b_s34b_b79k"):
    category = category.strip() if category else ""
    return text_to_clip_embedding(
        category or "object", device, model_name, pretrained
    )


def category_to_clip_embedding_batch(categories, device="cuda",
                                     model_name="ViT-B-32",
                                     pretrained="laion2b_s34b_b79k"):
    return text_to_clip_embedding_batch(
        [category.strip() if category and category.strip() else "object"
         for category in categories],
        device, model_name, pretrained,
    )


def extract_category_from_sample_name(sample_name: str):
    parts = sample_name.split("_")
    return parts[1] if len(parts) == 5 else "Unknown"
