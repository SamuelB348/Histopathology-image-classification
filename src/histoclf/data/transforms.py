"""Image transforms and the normalization statistics of each pretrained backbone."""

from __future__ import annotations

import torch
from torchvision.transforms import InterpolationMode, v2

from histoclf.config import TransformConfig

NORMALIZATION = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "hibou": ((0.7068, 0.5755, 0.722), (0.195, 0.2316, 0.1816)),
    "h0-mini": ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)),
}


def build_transform(config: TransformConfig, train: bool) -> v2.Compose:
    """Resize and normalize, with random flips during training."""
    mean, std = NORMALIZATION[config.normalization]
    flips = [v2.RandomHorizontalFlip(p=0.5), v2.RandomVerticalFlip(p=0.5)] if train else []
    return v2.Compose(
        [
            v2.Resize((config.size, config.size), InterpolationMode(config.interpolation)),
            *flips,
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean, std=std),
        ]
    )
