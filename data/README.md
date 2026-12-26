# Data

The slides come from a private Kaggle competition of the *Artificial Neural Networks and Deep
Learning* course (Politecnico di Milano, 2025-2026). They are not redistributed here. Place the
competition files as follows:

```
data/
├── train_data/              img_0000.png, mask_0000.png, ... (691 slides and their ROI masks)
├── test_data/               img_0000.png, mask_0000.png, ... (477 slides and their ROI masks)
├── train_labels.csv         columns: sample_index, label
├── train_shrek_images.csv   (tracked) 60 slides to exclude
└── train_blob_images.csv    (tracked) 50 slides to exclude
```

To keep the images elsewhere, pass `--data-dir` to the scripts.

## Excluded slides

Part of the training set was corrupted. We reviewed it by hand and excluded 110 slides:

- `train_shrek_images.csv`: a Shrek picture is pasted over the slide, which makes it unusable.
- `train_blob_images.csv`: green stains cover the tissue. Clean copies of these slides are already in
  the dataset, so keeping them would add duplicates.

This leaves 581 training slides: 150 HER2(+), 158 Luminal A, 204 Luminal B and 69 Triple negative.
