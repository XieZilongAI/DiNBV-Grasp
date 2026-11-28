from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


DEFAULT_DISTANCE_RANGE = (1.0, 6.0)


def normalize_distance(distance: float,
                       distance_range: Sequence[float] = DEFAULT_DISTANCE_RANGE) -> float:
    minimum, maximum = float(distance_range[0]), float(distance_range[1])
    if maximum <= minimum:
        raise ValueError("distance_range must have maximum > minimum")
    return float(np.clip((float(distance) - minimum) / (maximum - minimum), 0.0, 1.0))


def linearize_sapien_depth(depth: np.ndarray, near: float, far: float) -> np.ndarray:
    if near <= 0 or far <= near:
        raise ValueError("Expected 0 < near < far")
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth >= 0.0) & (depth < 1.0)
    metric = np.zeros_like(depth, dtype=np.float32)
    metric[valid] = near * far / (far + depth[valid] * (near - far))
    return metric


def prepare_depth(depth: np.ndarray, mode: str = "metric", near: float = 0.1,
                  far: float = 100.0) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    if mode == "sapien":
        return linearize_sapien_depth(depth, near, far)
    if mode == "metric":
        metric = depth.copy()
        metric[~np.isfinite(metric) | (metric <= 0)] = 0
        return metric
    if mode == "normalized":
        metric = depth.copy()
        metric[~np.isfinite(metric) | (metric <= 0) | (metric >= 1)] = 0
        return metric
    raise ValueError("Unknown depth mode: %s" % mode)


def _extract_depth_statistics(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    valid_mask = np.isfinite(depth) & (depth > 0)
    valid_depth = depth[valid_mask]
    if valid_depth.size == 0:
        return np.zeros(10, dtype=np.float32)

    clean_depth = np.where(valid_mask, depth, 0).astype(np.float32)
    gradient_x = np.abs(np.gradient(clean_depth, axis=1))
    gradient_y = np.abs(np.gradient(clean_depth, axis=0))
    sobel_x = cv2.Sobel(clean_depth, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(clean_depth, cv2.CV_64F, 0, 1, ksize=3)
    edge_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    mean = float(valid_depth.mean())
    return np.array([
        mean,
        float(valid_depth.std()),
        float(valid_depth.min()),
        float(valid_depth.max()),
        float(gradient_x[valid_mask].mean()),
        float(gradient_y[valid_mask].mean()),
        float(edge_magnitude[valid_mask].mean()),
        float(edge_magnitude[valid_mask].std()),
        float(valid_depth.size / depth.size),
        float((valid_depth > mean).mean()),
    ], dtype=np.float32)


def _image_to_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype == np.uint8:
        return image
    image = np.asarray(image, dtype=np.float32)
    if image.size and float(np.nanmax(image)) <= 1.0:
        image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


class DINOv3BaseFeatureExtractor:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu",
                 model_name="vit_base_patch16_dinov3.lvd1689m", pretrained=True,
                 distance_range=DEFAULT_DISTANCE_RANGE, depth_mode="metric",
                 projection_seed=0):
        import timm

        self.device = device
        self.model_name = model_name
        self.distance_range = tuple(distance_range)
        self.depth_mode = depth_mode
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0,
        ).eval().to(device)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(projection_seed)
            self.projection = nn.Linear(self.backbone.num_features, 512, bias=False)
            nn.init.orthogonal_(self.projection.weight)
        self.projection.eval().to(device)
        for parameter in self.projection.parameters():
            parameter.requires_grad_(False)

        data_config = timm.data.resolve_model_data_config(self.backbone)
        self.transform = timm.data.create_transform(**data_config, is_training=False)
        print("DINOv3 extractor %s initialized on %s" % (model_name, device))

    def extract_visual_features(self, image):
        pil_image = Image.fromarray(_image_to_uint8(image)).convert("RGB")
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.backbone(tensor)
            if isinstance(features, (tuple, list)):
                features = features[0]
            if features.dim() > 2:
                features = features.mean(dim=(-2, -1))
            features = self.projection(features)
        return features.float().cpu().numpy().reshape(-1)

    def extract_depth_statistics(self, depth):
        return _extract_depth_statistics(depth)

    def extract(self, image, depth, distance, near=0.1, far=100.0):
        visual = self.extract_visual_features(image)
        metric_depth = prepare_depth(depth, self.depth_mode, near, far)
        depth_features = self.extract_depth_statistics(metric_depth)
        distance_feature = np.array([
            normalize_distance(distance, self.distance_range)
        ], dtype=np.float32)
        return np.concatenate([visual, depth_features, distance_feature]).astype(np.float32)

    def extract_batch(self, images, depths, distances, batch_size=16):
        return np.stack([
            self.extract(image, depth, distance)
            for image, depth, distance in zip(images, depths, distances)
        ])


class CNNFeatureExtractor:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu",
                 distance_range=DEFAULT_DISTANCE_RANGE, depth_mode="metric"):
        import torchvision.models as models
        import torchvision.transforms as transforms

        self.device = device
        self.distance_range = tuple(distance_range)
        self.depth_mode = depth_mode
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Identity()
        self.model.eval().to(device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def extract_cnn_features(self, image):
        tensor = self.transform(_image_to_uint8(image)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model(tensor)
        return features.cpu().numpy().reshape(-1)

    def extract(self, image, depth, distance, near=0.1, far=100.0):
        visual = self.extract_cnn_features(image)
        metric_depth = prepare_depth(depth, self.depth_mode, near, far)
        depth_features = _extract_depth_statistics(metric_depth)
        distance_feature = np.array([
            normalize_distance(distance, self.distance_range)
        ], dtype=np.float32)
        return np.concatenate([visual, depth_features, distance_feature]).astype(np.float32)


class SimpleFeatureExtractor:
    def __init__(self, distance_range=DEFAULT_DISTANCE_RANGE):
        self.distance_range = tuple(distance_range)

    def extract(self, image, depth, distance):
        gray = cv2.cvtColor(_image_to_uint8(image), cv2.COLOR_RGB2GRAY)
        clarity = cv2.Laplacian(gray, cv2.CV_64F).var()
        valid_depth = depth[np.isfinite(depth) & (depth > 0)]
        depth_std = min(float(valid_depth.std()) * 10, 1.0) if valid_depth.size else 0.0
        valid_ratio = float(valid_depth.size / depth.size) if valid_depth.size else 0.0
        return np.array([
            normalize_distance(distance, self.distance_range),
            min(clarity / 1000.0, 1.0), gray.std() / 255.0,
            depth_std, valid_ratio,
        ], dtype=np.float32)

    def extract_batch(self, images, depths, distances):
        return np.stack([
            self.extract(image, depth, distance)
            for image, depth, distance in zip(images, depths, distances)
        ])
