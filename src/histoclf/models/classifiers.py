"""Classification heads on top of a pretrained backbone."""

from __future__ import annotations

import torch
from torch import nn

from histoclf.models.backbones import Backbone


class TransferClassifier(nn.Module):
    """Linear classifier on the features of a single image (a slide or a patch)."""

    def __init__(
        self,
        backbone: Backbone,
        num_classes: int,
        dropout: float = 0.5,
        freeze_backbone: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone = backbone.load(pretrained)
        self.backbone.requires_grad_(not freeze_backbone)
        self.pool = backbone.pool
        self.head = nn.Sequential(
            nn.Dropout(p=dropout), nn.Linear(backbone.feature_dim, num_classes)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.backbone(images)))


class AttentionMIL(nn.Module):
    """Gated attention-based multiple instance learning (Ilse et al., 2018).

    Features are extracted from every patch of a bag, then averaged with learned attention weights
    before the final classification. Only the slide needs a label.
    """

    def __init__(
        self,
        backbone: Backbone,
        num_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.5,
        freeze_backbone: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone = backbone.load(pretrained)
        self.backbone.requires_grad_(not freeze_backbone)
        self.pool = backbone.pool

        dim = backbone.feature_dim
        self.attention_V = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Sigmoid())
        self.attention_weights = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self, patches: torch.Tensor, mask: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Classify bags of shape (B, N, 3, H, W). ``mask`` (B, N) is 0 for padding."""
        features = self.pool(self.backbone(patches.flatten(0, 1)))
        features = features.unflatten(0, patches.shape[:2])  # (B, N, dim)

        scores = self.attention_weights(self.attention_V(features) * self.attention_U(features))
        # -1e4 rather than -inf: it fits in half precision and vanishes after the softmax.
        scores = scores.squeeze(-1).masked_fill(mask == 0, -1e4)
        attention = torch.softmax(scores, dim=1)

        pooled = torch.bmm(attention.unsqueeze(1), features).squeeze(1)
        logits = self.classifier(pooled)
        return (logits, attention) if return_attention else logits
