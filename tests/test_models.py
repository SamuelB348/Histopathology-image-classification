import pytest
import torch
from torch import nn

from histoclf.config import ExperimentConfig, ModelConfig
from histoclf.inference import aggregate, make_submission
from histoclf.models import AttentionMIL, build_model, load_checkpoint


def test_only_the_head_is_trained(tiny_backbone):
    model = build_model(ExperimentConfig("t", "patch", model=ModelConfig(backbone="tiny")))
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"head.1.weight", "head.1.bias"}
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 4)


def test_attention_ignores_padding(tiny_backbone):
    model = AttentionMIL(tiny_backbone, num_classes=4).eval()
    bags, mask = torch.rand(2, 5, 3, 32, 32), torch.ones(2, 5)
    mask[0, 2:] = 0
    logits, attention = model(bags, mask, return_attention=True)
    assert logits.shape == (2, 4)
    assert attention[0, 2:].max() < 1e-6
    torch.testing.assert_close(attention.sum(dim=1), torch.ones(2))

    changed = bags.clone()
    changed[0, 2:] = 1.0
    torch.testing.assert_close(model(changed, mask), logits)


def test_unknown_backbone():
    with pytest.raises(ValueError, match="Unknown backbone"):
        build_model(ExperimentConfig("t", "slide", model=ModelConfig(backbone="nope")))


def test_notebook_checkpoints_can_be_loaded(tmp_path, tiny_backbone):
    """The notebook named the MIL backbone ``feature_extractor``."""
    config = ExperimentConfig("t", "bag", model=ModelConfig(backbone="tiny"))
    source = build_model(config)
    legacy = {
        k.replace("backbone.", "feature_extractor.", 1): v for k, v in source.state_dict().items()
    }
    torch.save(legacy, tmp_path / "legacy.pt")
    restored = load_checkpoint(build_model(config), tmp_path / "legacy.pt")
    for name, value in source.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)


def test_notebook_resnet_checkpoint_can_be_loaded(tmp_path):
    """The notebook replaced ``fc`` inside the ResNet instead of adding a separate head."""
    config = ExperimentConfig("t", "slide", model=ModelConfig(backbone="resnet50"))
    model = build_model(config, pretrained=False)
    legacy = {k.replace("head.", "backbone.fc.", 1): v for k, v in model.state_dict().items()}
    legacy["backbone.fc.1.bias"] = torch.arange(4.0)
    torch.save(legacy, tmp_path / "legacy.pt")
    restored = load_checkpoint(model, tmp_path / "legacy.pt")
    assert isinstance(restored.head[1], nn.Linear)
    assert restored.head[1].bias.tolist() == [0, 1, 2, 3]


def test_aggregation_methods_can_disagree():
    filenames = ["a", "a", "a", "b"]
    logits = torch.tensor(
        [[1.0, 0.0, 0.9, 0.0], [1.0, 0.0, 0.9, 0.0], [0.0, 5.0, 4.9, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    assert aggregate(filenames, logits, "majority") == {"a": 0, "b": 3}
    assert aggregate(filenames, logits, "mean") == {"a": 2, "b": 3}
    assert aggregate(filenames, logits, "max") == {"a": 1, "b": 3}


def test_submission_covers_every_slide():
    submission = make_submission({"b": 0}, ["a", "b"], fallback=2)
    assert submission["sample_index"].tolist() == ["a", "b"]
    assert submission["label"].tolist() == ["Luminal B", "HER2(+)"]
