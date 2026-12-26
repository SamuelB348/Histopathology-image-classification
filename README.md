# Breast cancer subtype classification from histopathology slides

Predicting the molecular subtype of a breast tumor (**Luminal A, Luminal B, HER2(+), Triple
negative**) from low-magnification microscope slides, by comparing whole-slide classification, patch
classification and attention-based multiple instance learning (MIL).

This was our second challenge for the *Artificial Neural Networks and Deep Learning* course at
Politecnico di Milano (December 2025). The code was first written as a single notebook, then
reorganized into this repository. Some methods, like self-supervised learning, were tested by another teammate and I couldn't retrieve the code so they don't appear in that repo.

![Slide and mask before and after preprocessing](images/preprocessing.png)

## The problem

- **Little data:** 691 labeled slides, of which 110 are corrupted. 581 remain after cleaning.
- **Low resolution:** slides are about 1000 to 6000 px wide, when pathology models are usually trained
  on tiles from slides up to 100,000 px wide.
- **Imbalanced classes:** 204 Luminal B slides for only 69 Triple negative.
- **Weak labels:** one label per slide, plus a mask of the regions of interest (ROI).

## Approaches

For this project, we mainly used trasnfer learning approaches, where we use a frozen pretrained backbone and only train a small classification head.

| | Input | Backbone | Prediction for a slide |
|---|---|---|---|
| **Whole slide** | Slide cropped to its ROI, resized to 224 px | ResNet50 (ImageNet) or [Hibou-L](https://huggingface.co/histai/hibou-L) (pathology) | Direct |
| **Patches** | 224 px patches with at least 5% of ROI | Hibou-L | Mean of the logits, or majority vote |
| **Attention MIL** | Up to 50 patches of 128 px with at least 40% of tissue | [H0-mini](https://huggingface.co/bioptimus/H0-mini) (pathology) | Learned weighted average of the patches |

The patch approach assumes that every patch shows the subtype of its slide. MIL drops this assumption
and learns which patches matter ([Ilse et al., 2018](https://arxiv.org/abs/1802.04712)). It ignores
the ROI masks and finds the tissue with an Otsu threshold instead.

| Patches in the ROI | Patches on all the tissue (MIL) |
|---|---|
| ![ROI patches](images/patches_roi.png) | ![Tissue patches](images/patches_otsu.png) |

## Results

| Approach | Test F1 (Kaggle) |
|---|---|
| **Patches, mean of logits** | **0.441** |
| Patches, majority vote | 0.435 |
| Attention MIL | 0.428 |
| MoCo pretraining * | 0.356 |
| Whole slide, Hibou-L | 0.344 |
| Whole slide, ResNet50 | 0.306 |
| SimCLR pretraining * | 0.237 |

\* Backbones we trained ourselves on the slides with contrastive learning. This code is not part of
the repository, as explained above.

- **Looking closer helps the most.** Working on patches instead of a resized slide gave the largest
  gain with the same backbone (0.344 to 0.441), although the normalization bug may explain part of it.
- **Pathology backbones beat ImageNet**, even on slides at a much lower magnification than the ones
  they were trained on.
- **Overfitting comes quickly.** For MIL, the validation loss stops improving around epoch 20 while the
  training loss keeps falling.

![Training curves of the MIL model](images/mil_history.png)

**How to read these numbers.** They come from the original trainings, no model was trained again with
this repository. Also, this project started as a Kaggle competition that is no longer available. The results, such as the test scores, come from that competition and can no longer be verified, because we never had access to the test labels.

At first glance, these results seem low (F1 of 0.44 at best), but they are understandable given the very low resolution of the images. Such slides are traditionally processed at tens of thousands of pixels wide, which gives much more detail. Working with this limitation was the point of the challenge, and our results placed us in the top 10 out of 200 teams in the Kaggle challenge.

## Usage

Python 3.10 or later is required, and a GPU is recommended for training.

```bash
git clone https://github.com/SamuelB348/Histopathology-image-classification.git
cd Histopathology-image-classification
pip install -e .
```

Then place the dataset as described in [`data/README.md`](data/README.md). H0-mini is gated: request
access on its page and run `huggingface-cli login`. Hibou-L runs model code from its Hugging Face page.

```bash
# Train, evaluate on the validation split, save weights, metrics and figures in outputs/<name>/
python scripts/train.py --config configs/patch_hibou.yaml

# Predict the test set and write a submission file
python scripts/predict.py --config configs/patch_hibou.yaml \
    --checkpoint outputs/patch_hibou/model.pt --aggregation mean
```

| Config | Experiment |
|---|---|
| [`slide_resnet50.yaml`](configs/slide_resnet50.yaml) | Whole slide, ImageNet features |
| [`slide_hibou.yaml`](configs/slide_hibou.yaml) | Whole slide, pathology features |
| [`patch_hibou.yaml`](configs/patch_hibou.yaml) | Patches and aggregation |
| [`mil_h0mini.yaml`](configs/mil_h0mini.yaml) | Attention MIL |

Some options are implemented but have no recorded result: the `phikon-v2` and `uni` backbones, and MIL
with `hibou-l`.

For a visual tour of the preprocessing, open
[`notebooks/preprocessing_demo.ipynb`](notebooks/preprocessing_demo.ipynb).

## Project structure

```
configs/              one YAML file per experiment
data/                 dataset location and lists of excluded slides
notebooks/            preprocessing demo
scripts/              train.py and predict.py
src/histoclf/
├── config.py         configuration schema
├── data/             cleaning, cropping, patch extraction, datasets
├── models/           backbones, linear classifier, attention MIL
├── experiment.py     from a config to datasets
├── training.py       training loop and early stopping
├── inference.py      prediction, aggregation, submission
└── visualization.py  figures
tests/                run on synthetic slides, without the dataset or a GPU
```

Run the tests with `pip install -e ".[dev]"` then `pytest`.

## Going further

- K-fold cross-validation, to compare models with more than 60 validation slides.
- Longer contrastive pretraining with larger batches, which were limited to 32 by memory.
- Precomputing the features of the frozen backbones, to make training much faster.

## Authors

Samuel Beziat, Pierre Champion and Baptiste Montagnes.
