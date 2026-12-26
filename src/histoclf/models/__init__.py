"""Models: frozen pretrained backbones with a small trainable head."""

from histoclf.models.build import build_model, load_checkpoint
from histoclf.models.classifiers import AttentionMIL, TransferClassifier

__all__ = ["AttentionMIL", "TransferClassifier", "build_model", "load_checkpoint"]
