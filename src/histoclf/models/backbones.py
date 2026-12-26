"""Pretrained feature extractors.

UNI and H0-mini are gated on Hugging Face: request access on their model page, then run
``hf auth login``. Hibou-L runs model code downloaded from its Hugging Face repository.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import timm
import torch
import torchvision
from torch import nn
from transformers import AutoConfig, AutoModel


def _resnet50(pretrained: bool) -> nn.Module:
    weights = torchvision.models.ResNet50_Weights.DEFAULT if pretrained else None
    model = torchvision.models.resnet50(weights=weights)
    model.fc = nn.Identity()
    return model


def _hugging_face(repo: str, **kwargs) -> Callable[[bool], nn.Module]:
    def load(pretrained: bool) -> nn.Module:
        if pretrained:
            return AutoModel.from_pretrained(repo, **kwargs)
        return AutoModel.from_config(AutoConfig.from_pretrained(repo, **kwargs), **kwargs)

    return load


def _timm(repo: str, **kwargs) -> Callable[[bool], nn.Module]:
    def load(pretrained: bool) -> nn.Module:
        return timm.create_model(f"hf-hub:{repo}", pretrained=pretrained, **kwargs)

    return load


def _identity(outputs: torch.Tensor) -> torch.Tensor:
    return outputs


def _hugging_face_cls(outputs) -> torch.Tensor:
    return outputs.last_hidden_state[:, 0]


def _first_token(outputs: torch.Tensor) -> torch.Tensor:
    return outputs[:, 0]


@dataclass(frozen=True)
class Backbone:
    load: Callable[[bool], nn.Module]
    feature_dim: int
    # Turns the raw output of the model into a (batch, feature_dim) tensor.
    pool: Callable[..., torch.Tensor] = _identity


BACKBONES: dict[str, Backbone] = {
    "resnet50": Backbone(_resnet50, 2048),
    "hibou-l": Backbone(
        _hugging_face("histai/hibou-L", trust_remote_code=True), 1024, _hugging_face_cls
    ),
    "phikon-v2": Backbone(_hugging_face("owkin/phikon-v2"), 1024, _hugging_face_cls),
    "uni": Backbone(
        _timm("MahmoodLab/uni", init_values=1e-5, dynamic_img_size=True, num_classes=0), 1024
    ),
    "h0-mini": Backbone(
        _timm("bioptimus/H0-mini", mlp_layer=timm.layers.SwiGLUPacked, act_layer=nn.SiLU),
        768,
        _first_token,
    ),
}
