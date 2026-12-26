"""A tiny synthetic dataset and backbone, so the tests need neither the real data nor a GPU."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from torch import nn

from histoclf.data.catalog import CLASS_NAMES
from histoclf.models.backbones import BACKBONES, Backbone

WIDTH, HEIGHT = 320, 256


def make_slide(rng: np.random.Generator, label: int) -> tuple[Image.Image, Image.Image]:
    """Light background, one colored tissue block, and an ROI inside the tissue."""
    pixels = np.full((HEIGHT, WIDTH, 3), 230, dtype=np.uint8)
    color = np.array([[200, 60, 90], [90, 60, 200], [160, 40, 160], [60, 90, 60]][label])
    noise = rng.integers(-20, 20, size=(200, 240, 3))
    pixels[30:230, 40:280] = np.clip(color + noise, 0, 255)
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask[60:200, 70:250] = 255
    return Image.fromarray(pixels), Image.fromarray(mask)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    (root / "train_data").mkdir()
    (root / "test_data").mkdir()

    rows = []
    for i in range(44):
        name, label = f"img_{i:04d}.png", i % 4
        image, mask = make_slide(rng, label)
        image.save(root / "train_data" / name)
        mask.save(root / "train_data" / name.replace("img_", "mask_"))
        rows.append({"sample_index": name, "label": CLASS_NAMES[label]})
    pd.DataFrame(rows).to_csv(root / "train_labels.csv", index=False)
    # Drops one HER2(+), one Luminal A and one Triple negative: Luminal B becomes the majority.
    excluded = pd.DataFrame({"filename": ["img_0000.png", "img_0001.png", "img_0003.png"]})
    excluded.to_csv(root / "exclude.csv", index=False)

    for i in range(5):
        name = f"img_{i:04d}.png"
        image, mask = make_slide(rng, i % 4)
        if i == 3:  # A slide without any region of interest
            mask = Image.new("L", mask.size)
        image.save(root / "test_data" / name)
        mask.save(root / "test_data" / name.replace("img_", "mask_"))
    return root


@pytest.fixture
def tiny_backbone(monkeypatch):
    def load(pretrained: bool) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(3, 8, 7, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )

    monkeypatch.setitem(BACKBONES, "tiny", Backbone(load, 8))
    return BACKBONES["tiny"]
