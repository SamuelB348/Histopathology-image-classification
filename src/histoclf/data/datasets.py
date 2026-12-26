"""PyTorch datasets.

Every dataset yields ``(inputs, label, filename)``, where ``inputs`` is the tuple of tensors to pass
to the model. Training and inference code can therefore ignore which kind of experiment is running.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping, Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from histoclf.data.patches import Box

NO_LABEL = -1  # Used for the test set

Sample = tuple[tuple[torch.Tensor, ...], int, str]
Transform = Callable[[Image.Image], torch.Tensor]


class SlideDataset(Dataset):
    """Whole slides, resized to the input size of the model."""

    def __init__(
        self,
        filenames: Sequence[str],
        images: Mapping[str, Image.Image],
        transform: Transform,
        labels: Sequence[int] | None = None,
    ):
        self.filenames = list(filenames)
        self.images = images
        self.transform = transform
        self.labels = [NO_LABEL] * len(self.filenames) if labels is None else list(labels)

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int) -> Sample:
        filename = self.filenames[index]
        return (self.transform(self.images[filename]),), int(self.labels[index]), filename


class PatchDataset(Dataset):
    """Individual patches, each one inheriting the label of its slide."""

    def __init__(
        self,
        filenames: Sequence[str],
        images: Mapping[str, Image.Image],
        boxes: Mapping[str, Sequence[Box]],
        transform: Transform,
        labels: Sequence[int] | None = None,
    ):
        self.images = images
        self.transform = transform
        labels = [NO_LABEL] * len(filenames) if labels is None else labels
        self.samples = [
            (filename, box, int(label))
            for filename, label in zip(filenames, labels, strict=True)
            for box in boxes[filename]
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Sample:
        filename, box, label = self.samples[index]
        return (self.transform(box.crop(self.images[filename])),), label, filename


class BagDataset(Dataset):
    """Slides seen as bags of patches, zero-padded to ``max_patches``.

    The inputs are the patches ``(max_patches, 3, H, W)`` and a mask equal to 1 for real patches and
    0 for padding. If a slide has too many patches, a random subset is drawn during training and an
    evenly spaced one otherwise, so that evaluation is deterministic.
    """

    def __init__(
        self,
        filenames: Sequence[str],
        images: Mapping[str, Image.Image],
        boxes: Mapping[str, Sequence[Box]],
        transform: Transform,
        max_patches: int,
        labels: Sequence[int] | None = None,
        random_subset: bool = False,
    ):
        self.filenames = list(filenames)
        self.images = images
        self.boxes = boxes
        self.transform = transform
        self.max_patches = max_patches
        self.labels = [NO_LABEL] * len(self.filenames) if labels is None else list(labels)
        self.random_subset = random_subset

    def __len__(self) -> int:
        return len(self.filenames)

    def _select(self, boxes: Sequence[Box]) -> list[Box]:
        if len(boxes) <= self.max_patches:
            return list(boxes)
        if self.random_subset:
            indices = torch.randperm(len(boxes))[: self.max_patches]
        else:
            indices = torch.linspace(0, len(boxes) - 1, self.max_patches).round().long()
        return [boxes[i] for i in indices.tolist()]

    def __getitem__(self, index: int) -> Sample:
        filename = self.filenames[index]
        image = self.images[filename]
        patches = torch.stack(
            [self.transform(box.crop(image)) for box in self._select(self.boxes[filename])]
        )
        bag = patches.new_zeros((self.max_patches, *patches.shape[1:]))
        bag[: len(patches)] = patches
        mask = torch.zeros(self.max_patches)
        mask[: len(patches)] = 1.0
        return (bag, mask), int(self.labels[index]), filename


def make_loader(
    dataset: Dataset, batch_size: int, shuffle: bool = False, num_workers: int | None = None
) -> DataLoader:
    """Create a ``DataLoader`` with sensible defaults for in-memory slides."""
    if num_workers is None:
        # Windows and macOS copy the whole slide cache into every worker, Linux shares it.
        num_workers = min(4, os.cpu_count() or 1) if sys.platform == "linux" else 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
