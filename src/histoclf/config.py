"""Experiment configuration, loaded from the YAML files in ``configs/``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml


@dataclass
class DataConfig:
    dir: str = "data"
    # CSV files (one ``filename`` column) listing corrupted training images to drop.
    exclude: list[str] = field(
        default_factory=lambda: ["data/train_shrek_images.csv", "data/train_blob_images.csv"]
    )
    val_fraction: float = 0.1


@dataclass
class PreprocessingConfig:
    # "roi": use the masks shipped with the dataset. "otsu": segment the tissue instead.
    mask: Literal["roi", "otsu"] = "roi"
    crop: bool = True
    # The crop is grown until its sides are multiples of this (clipped at the image border).
    divisible_by: int = 1
    # Path to a reference slide. Enables Macenko stain normalization when set.
    macenko_target: str | None = None
    clahe: bool = False
    remove_background: bool = False


@dataclass
class PatchConfig:
    size: int = 224
    overlap: int = 112
    # Minimum fraction of the patch that must be covered by the mask.
    min_coverage: float = 0.05
    # Bag experiments only: number of patches per slide seen by the model.
    max_per_bag: int = 50


@dataclass
class TransformConfig:
    normalization: Literal["imagenet", "hibou", "h0-mini"] = "imagenet"
    interpolation: Literal["bilinear", "bicubic"] = "bilinear"
    size: int = 224


@dataclass
class ModelConfig:
    backbone: str = "resnet50"
    dropout: float = 0.5
    freeze_backbone: bool = True
    hidden_dim: int = 128  # Attention MIL only


@dataclass
class TrainConfig:
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 1e-4
    patience: int = 20  # 0 disables early stopping
    monitor: Literal["val_loss", "val_f1"] = "val_loss"
    num_workers: int | None = None


@dataclass
class ExperimentConfig:
    name: str
    # "slide": one resized image per slide. "patch": one label per patch, aggregated afterwards.
    # "bag": attention-based multiple instance learning over the patches of a slide.
    task: Literal["slide", "patch", "bag"]
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    patches: PatchConfig = field(default_factory=PatchConfig)
    transform: TransformConfig = field(default_factory=TransformConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        if self.task not in ("slide", "patch", "bag"):
            raise ValueError(f"Unknown task: {self.task!r}")


_SECTIONS = {
    "data": DataConfig,
    "preprocessing": PreprocessingConfig,
    "patches": PatchConfig,
    "transform": TransformConfig,
    "model": ModelConfig,
    "train": TrainConfig,
}


def load_config(path: str | Path) -> ExperimentConfig:
    """Read a YAML experiment file. Unknown keys raise a ``TypeError``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sections = {key: cls(**raw.pop(key, {})) for key, cls in _SECTIONS.items()}
    return ExperimentConfig(**raw, **sections)
