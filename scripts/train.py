"""Train an experiment and evaluate it on the validation split.

Example: python scripts/train.py --config configs/mil_h0mini.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
from sklearn.metrics import f1_score

from histoclf.config import load_config
from histoclf.data.catalog import load_training_slides, split_slides
from histoclf.data.datasets import make_loader
from histoclf.experiment import build_dataset, prepare_slides
from histoclf.inference import aggregate, get_device, predict
from histoclf.models import build_model
from histoclf.training import fit, seed_everything
from histoclf.visualization import plot_confusion_matrix, plot_history


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="override data.dir from the config")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, help="override train.epochs from the config")
    args = parser.parse_args(argv)

    matplotlib.use("Agg")
    config = load_config(args.config)
    if args.epochs is not None:
        config.train.epochs = args.epochs
    data_dir = args.data_dir or Path(config.data.dir)
    output_dir = args.output_dir / config.name
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, output_dir / "config.yaml")

    seed_everything(config.seed)
    device = get_device()

    catalog = load_training_slides(data_dir, config.data.exclude)
    slides = prepare_slides(config, data_dir / "train_data", catalog["filename"].tolist())
    catalog = catalog[catalog["filename"].isin(slides.usable)]
    train, val = split_slides(catalog, config.data.val_fraction, config.seed)
    print(f"{len(train)} training slides, {len(val)} validation slides, device: {device}")

    options = config.train
    train_set = build_dataset(config, slides, train["filename"], train["label"], train=True)
    val_set = build_dataset(config, slides, val["filename"], val["label"])
    train_loader = make_loader(
        train_set, options.batch_size, shuffle=True, num_workers=options.num_workers
    )
    val_loader = make_loader(val_set, options.batch_size, num_workers=options.num_workers)

    model = build_model(config).to(device)
    history, best_epoch = fit(
        model, train_loader, val_loader, options, device, output_dir / "model.pt"
    )

    # Slide-level evaluation of the weights that were kept.
    result = predict(model, val_loader, device)
    label_of = dict(zip(val["filename"], val["label"], strict=True))
    metrics = {
        "best_epoch": best_epoch,
        "val_loss": history["val_loss"][best_epoch - 1],
        "val_f1": history["val_f1"][best_epoch - 1],
        "slide_f1": {},
    }
    for method in ("mean", "majority", "max") if config.task == "patch" else ("mean",):
        predictions = aggregate(result.filenames, result.logits, method)
        labels = [label_of[name] for name in predictions]
        predicted = list(predictions.values())
        metrics["slide_f1"][method] = float(f1_score(labels, predicted, average="weighted"))
        figure = plot_confusion_matrix(labels, predicted)
        figure.savefig(output_dir / f"confusion_matrix_{method}.png", dpi=150)
    plot_history(history, best_epoch).savefig(output_dir / "history.png", dpi=150)

    (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Results saved in {output_dir}")


if __name__ == "__main__":
    main()
