"""Prediction, aggregation of patch predictions and submission files."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from histoclf.data.catalog import CLASS_NAMES

Aggregation = Literal["mean", "majority", "max"]


class Predictions(NamedTuple):
    filenames: list[str]
    labels: torch.Tensor
    logits: torch.Tensor


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device) -> torch.amp.autocast:
    """Mixed precision on GPU, no-op on CPU."""
    return torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda")


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device, progress: bool = False
) -> Predictions:
    """Run the model on a dataset and return its logits on the CPU."""
    model.eval()
    filenames: list[str] = []
    labels, logits = [], []
    for inputs, batch_labels, batch_filenames in tqdm(loader, disable=not progress):
        with autocast(device):
            batch_logits = model(*(x.to(device, non_blocking=True) for x in inputs))
        filenames.extend(batch_filenames)
        labels.append(batch_labels)
        logits.append(batch_logits.float().cpu())
    return Predictions(filenames, torch.cat(labels), torch.cat(logits))


def aggregate(
    filenames: Sequence[str], logits: torch.Tensor, method: Aggregation = "mean"
) -> dict[str, int]:
    """Reduce patch logits to one predicted class per slide.

    - ``mean``: class with the highest logit once averaged over the patches.
    - ``majority``: most frequent patch prediction (lowest class index on ties).
    - ``max``: prediction of the most confident patch.

    With a single row per slide, all methods return the plain prediction of the model.
    """
    names = np.asarray(filenames)
    values = logits.numpy()
    result = {}
    for name in dict.fromkeys(filenames):
        rows = values[names == name]
        if method == "mean":
            label = rows.mean(axis=0).argmax()
        elif method == "majority":
            label = np.bincount(rows.argmax(axis=1)).argmax()
        elif method == "max":
            label = rows.max(axis=0).argmax()
        else:
            raise ValueError(f"Unknown aggregation method: {method!r}")
        result[name] = int(label)
    return result


def make_submission(
    predictions: dict[str, int], filenames: Sequence[str], fallback: int
) -> pd.DataFrame:
    """Build the Kaggle submission, in the order of ``filenames``.

    Slides without any usable patch have no prediction and get the ``fallback`` class.
    """
    missing = [f for f in filenames if f not in predictions]
    if missing:
        print(f"{len(missing)} slide(s) without patches set to {CLASS_NAMES[fallback]!r}")
    labels = [CLASS_NAMES[predictions.get(f, fallback)] for f in filenames]
    return pd.DataFrame({"sample_index": list(filenames), "label": labels})
