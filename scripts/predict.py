"""Predict the test set and write a Kaggle submission file.

Example: python scripts/predict.py --config configs/patch_hibou.yaml \
    --checkpoint outputs/patch_hibou/model.pt --aggregation mean
"""

from __future__ import annotations

import argparse
from pathlib import Path

from histoclf.config import load_config
from histoclf.data.catalog import list_slides, load_training_slides
from histoclf.data.datasets import make_loader
from histoclf.experiment import build_dataset, prepare_slides
from histoclf.inference import aggregate, get_device, make_submission, predict
from histoclf.models import build_model, load_checkpoint
from histoclf.training import seed_everything


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="override data.dir from the config")
    parser.add_argument(
        "--output", type=Path, help="default: submission.csv next to the checkpoint"
    )
    parser.add_argument(
        "--aggregation",
        choices=("mean", "majority", "max"),
        default="mean",
        help="how patch predictions are combined (only matters for patch experiments)",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    seed_everything(config.seed)
    device = get_device()
    data_dir = args.data_dir or Path(config.data.dir)
    output = args.output or args.checkpoint.with_name("submission.csv")

    model = load_checkpoint(build_model(config, pretrained=False), args.checkpoint).to(device)

    filenames = list_slides(data_dir / "test_data")
    slides = prepare_slides(config, data_dir / "test_data", filenames)
    dataset = build_dataset(config, slides, slides.usable)
    loader = make_loader(dataset, config.train.batch_size, num_workers=config.train.num_workers)
    result = predict(model, loader, device, progress=True)

    majority_class = int(load_training_slides(data_dir, config.data.exclude)["label"].mode()[0])
    predictions = aggregate(result.filenames, result.logits, args.aggregation)
    submission = make_submission(predictions, filenames, fallback=majority_class)
    submission.to_csv(output, index=False)
    print(f"{len(submission)} predictions saved to {output}")


if __name__ == "__main__":
    main()
