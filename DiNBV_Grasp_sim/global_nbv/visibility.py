from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image


class SAM3TargetSegmenter:
    def __init__(self, checkpoint_path=None, device="cuda", confidence_threshold=0.5):
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as error:
            raise RuntimeError(
                "SAM3 is required for target visibility. Install the official "
                "facebookresearch/sam3 package in its own Python 3.12/PyTorch 2.7+ environment."
            ) from error
        self.device_type = device.split(":", 1)[0]
        kwargs = {"device": device}
        if checkpoint_path is not None:
            kwargs["checkpoint_path"] = checkpoint_path
        self.model = build_sam3_image_model(**kwargs)
        self.processor = Sam3Processor(
            self.model, confidence_threshold=confidence_threshold
        )

    def segment(self, rgb: np.ndarray, target_instruction: str) -> Optional[np.ndarray]:
        import torch

        image = Image.fromarray(_to_uint8(rgb)).convert("RGB")
        with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):
            state = self.processor.set_image(image)
            output = self.processor.set_text_prompt(
                state=state, prompt=target_instruction
            )
        masks = output.get("masks")
        scores = output.get("scores")
        if masks is None or len(masks) == 0:
            return None
        masks = _to_numpy(masks)
        scores = _to_numpy(scores).reshape(-1) if scores is not None else np.zeros(len(masks))
        best = int(np.argmax(scores))
        mask = np.asarray(masks[best]).squeeze().astype(bool)
        if mask.shape != rgb.shape[:2]:
            raise RuntimeError("SAM3 returned a mask with shape %s for image %s" % (
                mask.shape, rgb.shape[:2]
            ))
        return mask


def _to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def _to_uint8(rgb):
    rgb = np.asarray(rgb)
    if rgb.dtype == np.uint8:
        return rgb
    rgb = rgb.astype(np.float32)
    if rgb.size and np.nanmax(rgb) <= 1.0:
        rgb = rgb * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


class DepthCorrectedVisibility:
    def __init__(self, reference_areas: Dict[str, Tuple[float, float]], segmenter):
        self.reference_areas = reference_areas
        self.segmenter = segmenter

    def calibrate(self, category: str, mask: np.ndarray, depth: np.ndarray):
        area, target_depth = self._measure(mask, depth)
        self.reference_areas[category] = (area, target_depth)

    @staticmethod
    def _measure(mask, depth):
        mask = np.asarray(mask, dtype=bool)
        values = np.asarray(depth)[mask]
        values = values[np.isfinite(values) & (values > 0)]
        if not mask.any() or values.size == 0:
            raise ValueError("A non-empty target mask and metric depth are required")
        return float(mask.sum()), float(np.median(values))

    def evaluate(self, rgb, depth, category, target_instruction):
        prompt = category if category and category != "Unknown" else target_instruction
        mask = self.segmenter.segment(rgb, prompt)
        if mask is None or not mask.any() or category not in self.reference_areas:
            return 0.0, mask
        try:
            area, target_depth = self._measure(mask, depth)
        except ValueError:
            return 0.0, mask
        reference_area, reference_depth = self.reference_areas[category]
        visibility = (area / reference_area) * (target_depth / reference_depth) ** 2
        return float(np.clip(visibility, 0.0, 1.0)), mask
