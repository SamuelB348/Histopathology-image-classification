"""Loading, cleaning and cropping of slides and their masks."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from histoclf.config import PreprocessingConfig


class Slide(NamedTuple):
    image: Image.Image
    mask: Image.Image


def _expand(low: int, high: int, multiple: int, limit: int) -> tuple[int, int]:
    """Grow the inclusive range [low, high] to a multiple of ``multiple``, within [0, limit)."""
    missing = -(high - low + 1) % multiple
    low -= missing // 2
    high += missing - missing // 2
    return max(0, low), min(limit - 1, high)


def crop_to_mask(image: Image.Image, mask: Image.Image, divisible_by: int = 1) -> Slide:
    """Crop the image and its mask to the smallest rectangle containing the mask.

    The rectangle is grown so that its sides are multiples of ``divisible_by``, unless it hits the
    border of the image. An empty mask leaves the slide untouched.
    """
    ys, xs = np.where(np.asarray(mask) > 0)
    if len(xs) == 0:
        return Slide(image, mask)

    x_min, x_max = _expand(int(xs.min()), int(xs.max()), divisible_by, image.width)
    y_min, y_max = _expand(int(ys.min()), int(ys.max()), divisible_by, image.height)
    box = (x_min, y_min, x_max + 1, y_max + 1)
    return Slide(image.crop(box), mask.crop(box))


def otsu_tissue_mask(image: Image.Image) -> Image.Image:
    """Segment tissue from background with an Otsu threshold on the saturation channel."""
    saturation = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2HSV)[:, :, 1]
    _, mask = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(mask)


def read_slide(path: str | Path) -> Slide:
    """Read a slide and the ROI mask stored next to it."""
    path = Path(path)
    image = Image.open(path).convert("RGB")
    mask = Image.open(path.with_name(path.name.replace("img_", "mask_"))).convert("L")
    return Slide(image, mask)


def preprocess_slide(slide: Slide, config: PreprocessingConfig) -> Slide:
    """Pick the mask selected in ``config``, then crop the slide around it."""
    image, mask = slide
    if config.mask == "otsu":
        mask = otsu_tissue_mask(image)
    return crop_to_mask(image, mask, config.divisible_by) if config.crop else Slide(image, mask)


def load_slides(
    directory: str | Path, filenames: Sequence[str], config: PreprocessingConfig
) -> dict[str, Slide]:
    """Read and preprocess slides, keeping all of them in memory."""
    directory = Path(directory)

    def load(filename: str) -> Slide:
        return preprocess_slide(read_slide(directory / filename), config)

    with ThreadPoolExecutor(max_workers=4) as pool:
        slides = list(tqdm(pool.map(load, filenames), total=len(filenames), desc="Loading slides"))
    return dict(zip(filenames, slides, strict=True))
