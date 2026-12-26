# Breast cancer subtype classification from histopathology slides

Predicting the molecular subtype of a breast tumor (**Luminal A, Luminal B, HER2(+), Triple
negative**) from low-magnification microscope slides, by comparing whole-slide classification, patch
classification and attention-based multiple instance learning (MIL).

This was our second challenge for the *Artificial Neural Networks and Deep Learning* course at
Politecnico di Milano (December 2025). The code was first written as a single notebook, then
reorganized into this repository.

![Slide and mask before and after preprocessing](assets/preprocessing.png)

## The problem

- **Little data:** 691 labeled slides, of which 110 are corrupted. 581 remain after cleaning.
- **Low resolution:** slides are about 1000 to 6000 px wide, when pathology models are usually trained
  on tiles from slides up to 100,000 px wide.
- **Imbalanced classes:** 204 Luminal B slides for only 69 Triple negative.
- **Weak labels:** one label per slide, plus a mask of the regions of interest (ROI).

## Approaches

All models use a frozen pretrained backbone and only train a small classification head.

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
| ![ROI patches](assets/patches_roi.png) | ![Tissue patches](assets/patches_otsu.png) |

## Results

| Approach | Test F1 (Kaggle) | Validation F1 |
|---|---|---|
| **Patches, mean of logits** | **0.441** | not recorded |
| Patches, majority vote | 0.435 | not recorded |
| Attention MIL | 0.428 | 0.456 |
| MoCo pretraining * | 0.356 | not recorded |
| Whole slide, Hibou-L | 0.344 | 0.466 † |
| Whole slide, ResNet50 | 0.306 | 0.287 † |
| SimCLR pretraining * | 0.237 | not recorded |

\* Backbones we trained ourselves on the slides with contrastive learning. This code is not part of
the repository.

† Original weights, evaluated again with this code after fixing the normalization of the validation
slides. The notebook reported 0.429 and 0.351. The Kaggle scores were obtained before this fix.

- **Looking closer helps the most.** Working on patches instead of a resized slide gave the largest
  gain with the same backbone (0.344 to 0.441), although the normalization bug may explain part of it.
- **Pathology backbones beat ImageNet**, even on slides at a much lower magnification than the ones
  they were trained on.
- **Overfitting comes quickly.** For MIL, the validation loss stops improving around epoch 20 while the
  training loss keeps falling.

![Training curves of the MIL model](assets/mil_history.png)

**How to read these numbers.** They come from the original trainings, no model was trained again with
this repository. The validation set has fewer than 60 slides, so one slide is worth almost 2 points and
small differences mean little. Validation scores are those of the weights that were kept (lowest
validation loss), not the best epoch.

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

Some options are implemented but have no recorded result: the `phikon-v2` and `uni` backbones, MIL with
`hibou-l`, Macenko stain normalization (`pip install -e ".[stain]"`), CLAHE and background removal.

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

## Differences with the original notebook

On the real dataset, this code finds the same slides, splits and patches as the notebook (for example
4,577 patches from 545 slides). These bugs were fixed along the way:

1. **Evaluation normalization.** Whole-slide validation and test images were normalized with
   `std=mean`. Fixing it changes about a third of the test predictions of the ResNet50 checkpoint.
2. **Test patches.** Test patches were located with the masks of the training slides.
3. **Tissue threshold.** MIL required 40% of tissue per patch in training but 20% at test time.
4. **Random evaluation.** MIL drew random patches at validation and test time, so predictions changed
   between runs. Evaluation now uses evenly spaced patches.
5. **Missing slides.** In the patch approach, slides without any patch were left out of the submission.
   They now get the majority class, as MIL already did.

## Going further

- K-fold cross-validation, to compare models with more than 60 validation slides.
- Longer contrastive pretraining with larger batches, which were limited to 32 by memory.
- Precomputing the features of the frozen backbones, to make training much faster.

## Authors

Samuel Honorat Beziat, Pierre Jean Champion and Baptiste Jean Montagnes.
