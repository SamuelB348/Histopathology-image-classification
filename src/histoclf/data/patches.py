"""Strategies to pick patch coordinates from a slide mask."""

from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image


class Box(NamedTuple):
    x: int
    y: int
    width: int
    height: int

    def crop(self, image: Image.Image) -> Image.Image:
        return image.crop((self.x, self.y, self.x + self.width, self.y + self.height))


def sliding_window(mask: Image.Image, size: int, overlap: int, min_coverage: float) -> list[Box]:
    """Tile the mask and keep the windows covered by at least ``min_coverage`` of white pixels."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    white = np.asarray(mask) == 255
    height, width = white.shape
    stride = size - overlap
    return [
        Box(x, y, size, size)
        for y in range(0, height - size + 1, stride)
        for x in range(0, width - size + 1, stride)
        if white[y : y + size, x : x + size].sum() >= size * size * min_coverage
    ]


def roi_clusters(
    mask: Image.Image, kernel_size: tuple[int, int] = (100, 100), min_area: float = 100
) -> list[Box]:
    """Merge nearby regions of interest by dilation and return one bounding box per cluster."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    dilated = cv2.dilate(np.asarray(mask), kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [Box(*cv2.boundingRect(c)) for c in contours if cv2.contourArea(c) >= min_area]
