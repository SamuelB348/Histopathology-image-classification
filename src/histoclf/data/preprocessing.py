"""Loading, cleaning and cropping of slides and their masks."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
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


def apply_clahe(image: Image.Image) -> Image.Image:
    """Enhance local contrast independently on each RGB channel."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    channels = [clahe.apply(channel) for channel in cv2.split(np.asarray(image))]
    return Image.fromarray(cv2.merge(channels))


def remove_background(slide: Slide, color: Sequence[int] = (0, 0, 0)) -> Slide:
    """Fill everything outside the mask with a constant color."""
    pixels = np.array(slide.image)
    pixels[np.asarray(slide.mask) == 0] = color
    return Slide(Image.fromarray(pixels), slide.mask)


class MacenkoNormalizer:
    """Macenko stain normalization towards a reference slide (needs the ``stain`` extra)."""

    def __init__(self, target: Image.Image):
        import torchstain

        self._normalizer = torchstain.normalizers.MacenkoNormalizer(backend="torch")
        self._normalizer.fit(self._to_tensor(target))

    @staticmethod
    def _to_tensor(image: Image.Image) -> torch.Tensor:
        return torch.from_numpy(np.array(image)).permute(2, 0, 1).float()

    def __call__(self, image: Image.Image) -> Image.Image:
        normalized, _, _ = self._normalizer.normalize(I=self._to_tensor(image), stains=False)
        return Image.fromarray(normalized.cpu().numpy().astype("uint8"))


def read_slide(path: str | Path) -> Slide:
    """Read a slide and the ROI mask stored next to it."""
    path = Path(path)
    image = Image.open(path).convert("RGB")
    mask = Image.open(path.with_name(path.name.replace("img_", "mask_"))).convert("L")
    return Slide(image, mask)


def preprocess_slide(
    slide: Slide, config: PreprocessingConfig, macenko: MacenkoNormalizer | None = None
) -> Slide:
    """Apply the steps enabled in ``config`` to a single slide."""
    image, mask = slide
    if macenko is not None:
        image = macenko(image)
    if config.mask == "otsu":
        mask = otsu_tissue_mask(image)
    slide = crop_to_mask(image, mask, config.divisible_by) if config.crop else Slide(image, mask)
    if config.clahe:
        slide = Slide(apply_clahe(slide.image), slide.mask)
    if config.remove_background:
        slide = remove_background(slide)
    return slide


def load_slides(
    directory: str | Path, filenames: Sequence[str], config: PreprocessingConfig
) -> dict[str, Slide]:
    """Read and preprocess slides, keeping all of them in memory."""
    directory = Path(directory)
    macenko = None
    if config.macenko_target:
        target = read_slide(config.macenko_target)
        if config.crop:
            target = crop_to_mask(*target, config.divisible_by)
        macenko = MacenkoNormalizer(target.image)

    def load(filename: str) -> Slide:
        return preprocess_slide(read_slide(directory / filename), config, macenko)

    with ThreadPoolExecutor(max_workers=4) as pool:
        slides = list(tqdm(pool.map(load, filenames), total=len(filenames), desc="Loading slides"))
    return dict(zip(filenames, slides, strict=True))
