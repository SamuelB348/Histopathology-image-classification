"""Glue between a configuration and the datasets it describes."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image
from torch.utils.data import Dataset

from histoclf.config import ExperimentConfig
from histoclf.data.datasets import BagDataset, PatchDataset, SlideDataset
from histoclf.data.patches import Box, sliding_window
from histoclf.data.preprocessing import load_slides
from histoclf.data.transforms import build_transform


class PreparedSlides(NamedTuple):
    images: dict[str, Image.Image]
    boxes: dict[str, list[Box]]
    # Slides the model can be applied to: all of them, or those with at least one patch.
    usable: list[str]


def prepare_slides(
    config: ExperimentConfig, directory: str | Path, filenames: Sequence[str]
) -> PreparedSlides:
    """Load and preprocess slides, then locate their patches if the task needs them."""
    slides = load_slides(directory, filenames, config.preprocessing)
    images = {name: slide.image for name, slide in slides.items()}
    if config.task == "slide":
        return PreparedSlides(images, {}, list(filenames))

    options = config.patches
    boxes = {
        name: sliding_window(slide.mask, options.size, options.overlap, options.min_coverage)
        for name, slide in slides.items()
    }
    usable = [name for name in filenames if boxes[name]]
    print(f"{sum(map(len, boxes.values()))} patches from {len(usable)}/{len(filenames)} slides")
    return PreparedSlides(images, boxes, usable)


def build_dataset(
    config: ExperimentConfig,
    slides: PreparedSlides,
    filenames: Sequence[str],
    labels: Sequence[int] | None = None,
    train: bool = False,
) -> Dataset:
    """Create the dataset matching ``config.task``. ``train`` enables the random augmentations."""
    transform = build_transform(config.transform, train=train)
    if config.task == "slide":
        return SlideDataset(filenames, slides.images, transform, labels)
    if config.task == "patch":
        return PatchDataset(filenames, slides.images, slides.boxes, transform, labels)
    return BagDataset(
        filenames,
        slides.images,
        slides.boxes,
        transform,
        max_patches=config.patches.max_per_bag,
        labels=labels,
        random_subset=train,
    )
