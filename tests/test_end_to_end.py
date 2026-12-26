"""Train then predict through the command-line scripts, for each kind of experiment."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from histoclf.config import load_config
from histoclf.data.catalog import CLASS_NAMES
from histoclf.models.backbones import BACKBONES

ROOT = Path(__file__).parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_configs_are_valid(path):
    config = load_config(path)
    assert config.name == path.stem
    assert config.model.backbone in BACKBONES


def test_typos_in_configs_are_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: x\ntask: slide\ntrain:\n  batchsize: 3\n")
    with pytest.raises(TypeError):
        load_config(path)


@pytest.mark.parametrize("task", ["slide", "patch", "bag"])
def test_train_then_predict(task, data_dir, tmp_path, tiny_backbone):
    config = {
        "name": task,
        "task": task,
        "data": {"exclude": [str(data_dir / "exclude.csv")], "val_fraction": 0.2},
        "preprocessing": {"mask": "otsu" if task == "bag" else "roi", "divisible_by": 64},
        "patches": {"size": 64, "overlap": 32, "min_coverage": 0.4, "max_per_bag": 6},
        "transform": {"size": 32},
        "model": {"backbone": "tiny"},
        "train": {"batch_size": 8, "epochs": 2, "learning_rate": 0.01, "num_workers": 0},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    common = ["--config", str(config_path), "--data-dir", str(data_dir)]

    load_script("train").main([*common, "--output-dir", str(tmp_path)])
    metrics = json.loads((tmp_path / task / "metrics.json").read_text())
    assert metrics["best_epoch"] in (1, 2)
    assert set(metrics["slide_f1"]) == (
        {"mean", "majority", "max"} if task == "patch" else {"mean"}
    )

    checkpoint = tmp_path / task / "model.pt"
    load_script("predict").main([*common, "--checkpoint", str(checkpoint)])
    submission = pd.read_csv(tmp_path / task / "submission.csv")
    assert submission["sample_index"].tolist() == [f"img_{i:04d}.png" for i in range(5)]
    assert submission["label"].isin(CLASS_NAMES).all()
    if task == "patch":  # img_0003 has an empty mask, hence no patch
        assert submission["label"][3] == "Luminal B"
