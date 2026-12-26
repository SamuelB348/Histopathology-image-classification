"""Figures. Every function returns a matplotlib ``Figure``, to be shown or saved by the caller."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image
from sklearn.metrics import confusion_matrix

from histoclf.data.catalog import CLASS_NAMES
from histoclf.data.patches import Box
from histoclf.data.preprocessing import Slide


def plot_preprocessing(before: Sequence[Slide], after: Sequence[Slide]) -> Figure:
    """Compare slides and masks before and after preprocessing, one slide per row."""
    titles = ["Original slide", "Original mask", "Processed slide", "Processed mask"]
    fig, axes = plt.subplots(len(before), 4, figsize=(12, 2.4 * len(before)), squeeze=False)
    for row, (old, new) in enumerate(zip(before, after, strict=True)):
        for ax, title, image in zip(axes[row], titles, (*old, *new), strict=True):
            ax.imshow(image, cmap="gray" if image.mode == "L" else None)
            ax.axis("off")
            if row == 0:
                ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_patches(image: Image.Image, boxes: Sequence[Box], title: str = "") -> Figure:
    """Draw patch outlines over a slide."""
    fig, ax = plt.subplots(figsize=(10, 10 * image.height / image.width))
    ax.imshow(image)
    for x, y, width, height in boxes:
        ax.add_patch(Rectangle((x, y), width, height, linewidth=1.5, edgecolor="navy", fill=False))
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_history(history: Mapping[str, Sequence[float]], best_epoch: int | None = None) -> Figure:
    """Plot loss and F1 per epoch, with a vertical line on the epoch that was kept."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    for ax, metric, title in zip(
        axes, ("loss", "f1"), ("Cross-entropy", "Weighted F1"), strict=True
    ):
        ax.plot(epochs, history[f"train_{metric}"], "--", color="tab:gray", label="Training")
        ax.plot(epochs, history[f"val_{metric}"], color="tab:orange", label="Validation")
        if best_epoch is not None:
            ax.axvline(
                best_epoch, color="tab:blue", linewidth=1, label=f"Kept epoch ({best_epoch})"
            )
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return fig


def plot_confusion_matrix(labels: Sequence[int], predictions: Sequence[int]) -> Figure:
    matrix = confusion_matrix(labels, predictions, labels=range(len(CLASS_NAMES)))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    return fig
