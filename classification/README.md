# Classification stage (image-level labels): preserved from the original README

This is the earlier stage of the project: does a photo contain the annotated class `Crack`, and which of the 19 DACL10K
classes appear in it, using classical machine learning and ResNet-18. It is **separate from the segmentation benchmark**
(see the main README). The numbers below were produced on the Mac with the code in this folder and are copied here
unchanged; **they could not be re-verified in the 2026-11 audit** because the classification checkpoints and metric tables are
not on the cluster. "Test" here is the same 975-photo official validation split that the segmentation protocol reserves
(different models and task; see docs/TEST_PROTOCOL.md).

Code: `classification/train.py`, `evaluate.py`, `features.py`, `models.py`, `predict.py`, numbered scripts in
`classification/scripts/`, one JSON per experiment in `classification/configs/`. Shared data code: `src/data/dataset.py`.

## Results (measured)

### Binary `Crack` classification: test = official validation split (975 photos, 26% positive)

| model | accuracy | precision | recall | **F1** | ROC-AUC | PR-AUC | train time |
|---|---|---|---|---|---|---|---|
| majority class ("never crack") | 0.739 | 0.000 | 0.000 | 0.000 | – | – | 0 s |
| logistic regression (HOG + edge features) | 0.582 | 0.322 | 0.547 | 0.405 | 0.596 | 0.329 | 0.2 s |
| random forest (same features) | 0.724 | 0.419 | 0.154 | 0.225 | 0.633 | 0.351 | 7 s |
| ResNet-18, frozen backbone (head only) | 0.651 | 0.403 | 0.701 | 0.511 | 0.726 | 0.505 | 3 s* |
| **ResNet-18, fine-tuned, 224 px (selected on val)** | 0.683 | 0.431 | 0.681 | **0.528** | 0.749 | 0.553 | 2.6 min |
| ResNet-18, fine-tuned, 384 px + strong augmentation | 0.754 | 0.523 | 0.622 | 0.568 | 0.785 | 0.613 | 27.7 min |

\*plus 39 s, once, to compute and cache the frozen ResNet features. Threshold 0.5 for all models.

**Selected model:** the rule fixed in advance was "highest validation F1". By that rule the 224-px fine-tuned
ResNet-18 wins (val F1 0.529 vs 0.526 for the 384-px run). The 384-px run scores higher on test, but
picking it *because of* that would be test-set selection. Treat it as a promising lead to confirm with
repeated runs. Validation scores for every model are in `results/metrics/binary_comparison.csv`.

Learning-rate comparison (validation F1): frozen head 0.489–0.493 for lr ∈ {1e-3, 3e-4, 1e-4};
fine-tuning 0.472 / 0.514 / **0.529** for backbone lr 3e-4 / 1e-4 / 3e-5 (head lr = 10×).

### Multilabel, 19 classes: fine-tuned ResNet-18 (backbone lr 3e-5), test set

| | threshold 0.5 | per-class thresholds chosen on val |
|---|---|---|
| micro F1 | 0.591 | **0.601** |
| macro F1 | 0.535 | 0.538 |
| mean AP | 0.567 | 0.567 |
| exact-match ratio (all 19 right) | 0.072 | 0.061 |

Best classes (AP): Rust 0.85, PEquipment 0.83, Spalling 0.80, Graffiti 0.77. Worst: WConccor 0.13,
Rockpocket 0.19, Wetspot 0.39, ACrack 0.39. A frozen-backbone multilabel head reached val macro F1 0.456
(fine-tuned: 0.542). Per-class table: `results/metrics/multilabel_test_per_class.csv`.

### Training time (Apple M5 Pro, MPS)

| experiment | time |
|---|---|
| frozen ResNet features (computed once, cached) | 39 s |
| 3 frozen-head binary runs | 7 s total (after caching) |
| 3 fine-tuned binary runs (224 px) | 99 s + 100 s + 153 s ≈ 6 min |
| 1 fine-tuned binary run, 384 px + strong augmentation | 27.7 min (machine was swapping memory) |
| multilabel: frozen head + fine-tuned | 6 s + 7.4 min |
| classical features + LR + RF | 18 s + 0.2 s + 7 s per setting |
| **all neural-network training** | **≈ 42 min** |

A fine-tuning epoch at 224 px takes about 22 s when the machine is not under memory pressure.

## How good is the model?

* It **clearly beats** the trivial and classical baselines (F1 0.53 vs 0.41; ROC-AUC 0.75 vs ≤ 0.63).
  Learned features matter.
* In absolute terms it is **moderate**: at threshold 0.5 it finds about 68% of crack photos, and about 43% of its
  "crack" alarms are correct. It is not ready for unsupervised use; it is usable as a pre-filter that
  ranks photos for a human.
* Measured weaknesses (script 03):
  * **small cracks are missed:** recall is 52% for the smallest quarter vs 78% for the largest;
  * **false alarms on damage-rich surfaces:** 40% of no-crack photos with spalling are flagged, vs 16% for photos without other damage;
  * **ACrack-only photos are flagged 47% of the time.**
* Fine-tuning **overfits after 1–3 epochs** (training accuracy above 90% while validation loss rises).
* Possible near-duplicates across official splits don't explain the scores: removing 37 look-alike test
  photos changes test F1 by ≤ 0.002.

## How to improve it (ordered by expected value per effort)

1. **Use the polygons: train segmentation, then classify from the mask** (U-Net / SegFormer). The
   image-level label throws away where the crack is; pixel supervision teaches the network what a crack
   looks like instead of "damaged-looking surface". This is also the thesis direction.
2. **Higher resolution / tiling.** Cracks cover a median of 0.8% of a photo. Classify 384–512 px
   tiles (or the full image at higher resolution) and combine them with "any tile has a crack". The
   384-px run is a first hint (test F1 0.568), but it needs confirmation.
3. **Repeat runs with 3–5 seeds** and report mean ± std. Differences of 0.01–0.02 F1 between our runs
   are within noise.
4. **Regularise fine-tuning:** freeze the early stages and fine-tune only `layer3`–`layer4`, add a cosine
   learning-rate schedule, label smoothing, stronger but crack-safe augmentation (rotations, blur, noise).
5. **Bigger or more modern backbones** (ResNet-50, EfficientNet, ConvNeXt-Tiny), once the above is in place.
6. **Better labels:** treat `ACrack` as crack if the application allows it (a definition choice); review the
   most confident false positives for missing annotations.
7. **For the UGV:** label a few hundred UGV frames and fine-tune; that matters more than any of the above
   for real deployment.

## Rerun everything

```bash
# 1. EDA (builds results/metrics/splits.csv) and classical baselines
.venv/bin/python classification/scripts/01_eda.py
.venv/bin/python classification/scripts/02_classical_ml.py

# 2. Neural-network training (each config -> checkpoint, log, history, summary)
.venv/bin/python -m classification.train classification/configs/binary_frozen_lr1e-3.json classification/configs/binary_frozen_lr3e-4.json \
    classification/configs/binary_frozen_lr1e-4.json classification/configs/binary_finetune_lr3e-4.json \
    classification/configs/binary_finetune_lr1e-4.json classification/configs/binary_finetune_lr3e-5.json
.venv/bin/python -m classification.train classification/configs/binary_finetune_lr3e-5_384px_strongaug.json   # optional, slow
.venv/bin/python -m classification.train classification/configs/multilabel_frozen_lr3e-4.json classification/configs/multilabel_finetune_lr3e-5.json

# 3. Evaluation, multilabel analysis and inference
for s in 03_resnet_binary 04_multilabel_classification 05_inference; do
  .venv/bin/python classification/scripts/$s.py; done
```

