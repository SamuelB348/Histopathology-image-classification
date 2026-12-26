import numpy as np
import pytest
import torch
from PIL import Image

from histoclf.config import PreprocessingConfig, TransformConfig
from histoclf.data.catalog import load_training_slides, split_slides
from histoclf.data.datasets import BagDataset, PatchDataset
from histoclf.data.patches import Box, roi_clusters, sliding_window
from histoclf.data.preprocessing import Slide, crop_to_mask, load_slides, preprocess_slide
from histoclf.data.transforms import NORMALIZATION, build_transform


def rectangle_mask(size, box):
    mask = Image.new("L", size)
    mask.paste(255, box)
    return mask


def test_crop_is_the_bounding_box_of_the_mask():
    image = Image.new("RGB", (100, 80))
    slide = crop_to_mask(image, rectangle_mask((100, 80), (10, 20, 40, 50)))
    assert slide.image.size == slide.mask.size == (30, 30)
    assert np.all(np.asarray(slide.mask) == 255)


def test_crop_grows_to_a_multiple_and_stays_inside_the_image():
    image = Image.new("RGB", (100, 80))
    centered = crop_to_mask(image, rectangle_mask((100, 80), (40, 30, 60, 50)), divisible_by=32)
    assert centered.image.size == (32, 32)
    at_border = crop_to_mask(image, rectangle_mask((100, 80), (0, 0, 20, 20)), divisible_by=32)
    assert at_border.image.size == (26, 26)


def test_empty_mask_keeps_the_whole_slide():
    image = Image.new("RGB", (100, 80))
    assert crop_to_mask(image, Image.new("L", (100, 80))).image.size == (100, 80)


def test_sliding_window_filters_on_coverage():
    mask = rectangle_mask((8, 4), (0, 0, 4, 4))
    assert sliding_window(mask, size=4, overlap=2, min_coverage=1.0) == [(0, 0, 4, 4)]
    assert sliding_window(mask, size=4, overlap=2, min_coverage=0.5) == [(0, 0, 4, 4), (2, 0, 4, 4)]
    assert sliding_window(Image.new("L", (8, 4)), size=4, overlap=2, min_coverage=0.5) == []


def test_roi_clusters_merges_close_regions():
    mask = Image.new("L", (400, 100))
    mask.paste(255, (10, 40, 30, 60))
    mask.paste(255, (50, 40, 70, 60))
    mask.paste(255, (330, 40, 350, 60))
    assert len(roi_clusters(mask, kernel_size=(40, 40))) == 2


@pytest.mark.parametrize(
    "options", [{"clahe": True}, {"remove_background": True}, {"mask": "otsu"}]
)
def test_optional_preprocessing_steps(data_dir, options):
    config = PreprocessingConfig(**options)
    slide = load_slides(data_dir / "train_data", ["img_0002.png"], config)["img_0002.png"]
    assert slide.image.size == slide.mask.size
    if config.mask == "otsu":
        assert slide.image.size == (240, 200)  # The tissue block, not the ROI


def test_background_removal():
    slide = Slide(Image.new("RGB", (10, 10), "white"), rectangle_mask((10, 10), (0, 0, 5, 10)))
    config = PreprocessingConfig(crop=False, remove_background=True)
    pixels = np.asarray(preprocess_slide(slide, config).image)
    assert pixels[:, :5].min() == 255
    assert pixels[:, 5:].max() == 0


def test_macenko_normalization(data_dir):
    pytest.importorskip("torchstain")
    target = str(data_dir / "train_data" / "img_0002.png")
    slides = load_slides(
        data_dir / "train_data", ["img_0006.png"], PreprocessingConfig(macenko_target=target)
    )
    assert slides["img_0006.png"].image.size == (180, 140)


def test_catalog_drops_excluded_slides_and_splits_without_overlap(data_dir):
    slides = load_training_slides(data_dir, [data_dir / "exclude.csv"])
    assert len(slides) == 41
    assert "img_0001.png" not in set(slides["filename"])
    train, val = split_slides(slides, val_fraction=0.2, seed=42)
    assert set(train["filename"]).isdisjoint(val["filename"])
    assert set(val["label"]) == {0, 1, 2, 3}


@pytest.mark.parametrize("name", NORMALIZATION)
def test_evaluation_uses_the_same_statistics_as_training(name):
    """The notebook normalized its validation slides with ``std=mean``."""
    config = TransformConfig(normalization=name)
    image = Image.new("RGB", (50, 50), (120, 80, 160))
    train, evaluation = (build_transform(config, train=t)(image) for t in (True, False))
    torch.testing.assert_close(train, evaluation)
    mean, std = (torch.tensor(v) for v in NORMALIZATION[name])
    expected = (torch.tensor([120, 80, 160]) / 255 - mean) / std
    torch.testing.assert_close(evaluation[:, 0, 0], expected)


def gradient_image():
    row = np.tile(np.arange(200, dtype=np.uint8), (10, 1))
    return Image.fromarray(np.stack([row] * 3, axis=-1))


def to_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float()


def test_patch_dataset_inherits_slide_labels():
    boxes = {"a": [Box(0, 0, 10, 10), Box(50, 0, 10, 10)], "b": [Box(20, 0, 10, 10)]}
    images = {"a": gradient_image(), "b": gradient_image()}
    dataset = PatchDataset(["a", "b"], images, boxes, to_tensor, labels=[3, 1])
    assert [(label, name) for _, label, name in dataset] == [(3, "a"), (3, "a"), (1, "b")]
    assert dataset[1][0][0][0, 0, 0] == 50


def test_bag_dataset_pads_and_subsamples():
    boxes = {"small": [Box(0, 0, 10, 10)], "big": [Box(x, 0, 10, 10) for x in range(0, 190, 10)]}
    images = dict.fromkeys(boxes, gradient_image())
    dataset = BagDataset(["small", "big"], images, boxes, to_tensor, max_patches=4)

    (bag, mask), label, _ = dataset[0]
    assert bag.shape == (4, 3, 10, 10)
    assert mask.tolist() == [1, 0, 0, 0]
    assert bag[1:].abs().sum() == 0
    assert label == -1

    # Evaluation is deterministic and covers the slide from end to end.
    (bag, mask), _, _ = dataset[1]
    assert mask.tolist() == [1, 1, 1, 1]
    assert bag[:, 0, 0, 0].tolist() == [0, 60, 120, 180]
    torch.testing.assert_close(bag, dataset[1][0][0])


def test_bag_dataset_draws_random_patches_during_training():
    boxes = {"big": [Box(x, 0, 10, 10) for x in range(0, 190, 10)]}
    images = {"big": gradient_image()}
    dataset = BagDataset(["big"], images, boxes, to_tensor, max_patches=4, random_subset=True)
    torch.manual_seed(0)
    draws = {tuple(dataset[0][0][0][:, 0, 0, 0].tolist()) for _ in range(5)}
    assert len(draws) > 1
    assert all(len(set(draw)) == 4 for draw in draws)
