"""Build a model from its configuration and restore checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from histoclf.config import ExperimentConfig
from histoclf.data.catalog import CLASS_NAMES
from histoclf.models.backbones import BACKBONES
from histoclf.models.classifiers import AttentionMIL, TransferClassifier

# Parameter names used by the original notebook -> names used here.
_LEGACY_PREFIXES = {"backbone.fc.": "head.", "feature_extractor.": "backbone."}


def build_model(config: ExperimentConfig, pretrained: bool = True) -> nn.Module:
    """Create the model of an experiment.

    Use ``pretrained=False`` when a checkpoint is loaded right after, to skip the weight download.
    """
    options = config.model
    if options.backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {options.backbone!r}, choose from {sorted(BACKBONES)}")
    shared = {
        "backbone": BACKBONES[options.backbone],
        "num_classes": len(CLASS_NAMES),
        "dropout": options.dropout,
        "freeze_backbone": options.freeze_backbone,
        "pretrained": pretrained,
    }
    if config.task == "bag":
        return AttentionMIL(hidden_dim=options.hidden_dim, **shared)
    return TransferClassifier(**shared)


def load_checkpoint(model: nn.Module, path: str | Path) -> nn.Module:
    """Load weights saved by this package or by the original notebook."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    renamed = {}
    for key, value in state.items():
        for old, new in _LEGACY_PREFIXES.items():
            if key.startswith(old):
                key = new + key.removeprefix(old)
                break
        renamed[key] = value
    model.load_state_dict(renamed)
    return model
