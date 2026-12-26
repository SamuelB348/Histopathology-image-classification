"""Which slides exist, which are usable, and how they are split."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Alphabetical order, so the indices match the ones used in the original notebook.
CLASS_NAMES = ["HER2(+)", "Luminal A", "Luminal B", "Triple negative"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}


def list_slides(directory: str | Path) -> list[str]:
    """Return the sorted slide filenames (``img_*.png``), leaving out the masks."""
    return sorted(p.name for p in Path(directory).glob("img_*.png"))


def load_training_slides(data_dir: str | Path, exclude: Iterable[str | Path] = ()) -> pd.DataFrame:
    """Return one row per usable training slide, with columns ``filename`` and ``label``."""
    data_dir = Path(data_dir)
    labels = pd.read_csv(data_dir / "train_labels.csv")
    label_of = dict(zip(labels["sample_index"], labels["label"].map(CLASS_TO_IDX), strict=True))

    excluded: set[str] = set()
    for path in exclude:
        excluded.update(pd.read_csv(path)["filename"])

    filenames = [f for f in list_slides(data_dir / "train_data") if f not in excluded]
    return pd.DataFrame({"filename": filenames, "label": [label_of[f] for f in filenames]})


def split_slides(
    slides: pd.DataFrame, val_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split at slide level, so patches of a slide never end up on both sides."""
    train, val = train_test_split(
        slides, test_size=val_fraction, stratify=slides["label"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True)
