# Bridge-defect detection on DACL10K

ECE 9611 course project and master's research, by Meshal Salamah (single-author project).

Bridge-inspection photos from DACL10K v2 are used for two tasks, in two stages:

| | Stage 1: classification (baselines) | Stage 2: segmentation (main) |
|---|---|---|
| Question | Is there a defect in the photo? | Where is each defect, pixel by pixel? |
| Models | Majority class, logistic regression, random forest, ResNet-18 | U-Net, DeepLabV3+, SegFormer-B2, SegFormer-B5, YOLO11m-seg |
| Metrics | Accuracy, precision, recall, F1, ROC-AUC | IoU, Dice, precision, recall (per class and mean) |
| Best | Crack F1 0.528 (ResNet-18, fine-tuned) | SegFormer-B5, test mIoU 0.414, Dice 0.573 |
| Code | `classification/` | `src/`, `scripts/`, `configs/` |

The two stages answer different questions, so their scores are not comparable.

## Data

DACL10K v2 (Flotzinger et al., WACV 2024, CC BY-NC 4.0), not included; see `data/README.md`. Seven classes are used:
Crack, ACrack, Efflorescence, Rust, Cavity, Spalling, ExposedRebars (the other 12 count as background).

| split | photos | origin |
|---|---|---|
| train | 5,893 | 85 % of the official train split |
| val | 1,041 | 15 % of the official train split (stratified on Crack, seed 42) |
| test | 975 | the official validation split (the official test set is on a closed server, so scores are not leaderboard-comparable) |

Photos containing each class (train): Rust 2,919, Spalling 2,781, Crack 1,468, Efflorescence 1,273, Cavity 1,025,
ExposedRebars 654, ACrack 269. The seven classes cover only 8.7 % of the pixels. Imbalance is handled only by the Dice loss
(`results/figures/report_class_imbalance.png`; details in `docs/DATASET_AUDIT.md`).

## Stage 1 results: does the photo contain a Crack? (threshold 0.5, test = 975 photos, 26 % positive)

| model | val F1 | test accuracy | test precision | test recall | test F1 |
|---|---|---|---|---|---|
| majority class ("never crack") | 0.000 | 0.739 | 0.000 | 0.000 | 0.000 |
| logistic regression (HOG + edge features) | 0.390 | 0.582 | 0.322 | 0.547 | 0.405 |
| random forest (same features) | 0.233 | 0.724 | 0.419 | 0.154 | 0.225 |
| ResNet-18, frozen backbone | 0.493 | 0.651 | 0.403 | 0.701 | 0.511 |
| **ResNet-18, fine-tuned, 224 px (selected)** | **0.529** | 0.683 | 0.431 | 0.681 | **0.528** |
| ResNet-18, fine-tuned, 384 px + strong augmentation | 0.526 | 0.754 | 0.523 | 0.622 | 0.568 |

The model was chosen by highest validation F1, a rule fixed in advance. The 384 px run scores higher on test, but choosing
it for that reason would be test-set selection, so it is only a lead to confirm. Accuracy misleads here: always answering
"no crack" scores 0.739. The 19-label version reaches micro-F1 0.601 (`classification/README.md`). These numbers come from
the Mac runs and match `results/metrics/binary_comparison.csv`; they were not re-run on the cluster.

## Stage 2: segmentation

One split, seed 42, 512 x 512 input, one scorer for every model (`src/evaluation/metrics.py`, threshold 0.5; YOLO instance
confidence 0.25), scores at the original photo size. ImageNet-pretrained encoders are fine-tuned end to end with a Dice loss
(YOLO: COCO weights, Ultralytics recipe). Settings were chosen on validation only; one checkpoint per model was fixed by a written
rule before the test split was opened (`docs/FINAL_SELECTION.md`), and the test split was scored once (`docs/TEST_PROTOCOL.md`).

<!-- RESULTS:START -->

### Table 1. Final models

| Model | Params (M) | GFLOPs @512 | Latency (ms) | Val mIoU | Val Dice | Val mIoU @512 px | Test mIoU | Test Dice |
|---|---|---|---|---|---|---|---|---|
| U-Net (ResNet-50) | 32.5 | 86 | 7.0 | 0.358 | 0.507 | 0.333 | 0.325 | 0.479 |
| DeepLabV3+ (ResNet-50) | 26.7 | 73 | 5.6 | 0.392 | 0.541 | 0.363 | 0.336 | 0.491 |
| SegFormer-B2 | 24.7 | 50 | 11.6 | 0.438 | 0.583 | 0.406 | 0.369 | 0.528 |
| SegFormer-B5 | 82.0 | 148 | 34.0 | 0.445 | 0.592 | 0.414 | 0.414 | 0.573 |
| YOLO11m-seg | 22.4 | 72 | 11.5 | 0.297 | 0.435 | 0.273 | 0.272 | 0.411 |

Latency: network forward only, batch 1, 512 x 512, median of 200 runs, mean of two rounds, on an idle NVIDIA A100-SXM4-40GB (PyTorch 2.14.1, CUDA 13.2). These are A100 numbers, **not UGV deployment times**. GFLOPs count convolutions and matrix products only (2 x MACs).

### Table 2. Validation versus test, both protocols

| Model | Val mIoU, original | Test mIoU, original | Test minus val | Val mIoU @512 px | Test mIoU @512 px | Test minus val @512 |
|---|---|---|---|---|---|---|
| U-Net (ResNet-50) | 0.358 | 0.325 | -0.033 | 0.333 | 0.308 | -0.025 |
| DeepLabV3+ (ResNet-50) | 0.392 | 0.336 | -0.056 | 0.363 | 0.332 | -0.031 |
| SegFormer-B2 | 0.438 | 0.369 | -0.069 | 0.406 | 0.367 | -0.038 |
| SegFormer-B5 | 0.445 | 0.414 | -0.032 | 0.414 | 0.397 | -0.017 |
| YOLO11m-seg | 0.297 | 0.272 | -0.026 | 0.273 | 0.274 | +0.000 |

Validation scores are for the selected checkpoints, whose best epoch was chosen on validation, so some drop on test is expected; validation and test also come from different pools with a different class mix (docs/DATASET_AUDIT.md).

### Table 3. Seed-to-seed variation (validation, original size)

| Model | seed 42 | seed 7 | seed 123 | mean +/- sample std |
|---|---|---|---|---|
| SegFormer-B2 | 0.438 | 0.430 | 0.426 | 0.431 +/- 0.006 |
| SegFormer-B5 | 0.445 | 0.453 | 0.452 | 0.450 +/- 0.004 |

Three seeds only: no confidence interval or significance test is claimed. U-Net, DeepLabV3+ and YOLO11m-seg have one run each.

<!-- RESULTS:END -->

### Per class (SegFormer-B5)

![Per-class IoU and mean predicted probability, SegFormer-B5](results/figures/per_class_table_b5.png)

![Per-class test IoU, all models](results/figures/per_class_iou_comparison.png)

Cavity (0.195) and Crack (0.334) are the weakest classes for every model. ACrack scores highest despite the fewest photos:
it is a large patch, whereas a crack is a thin line where a 2 to 3 px offset ruins the overlap (59 % of Crack errors are edge
misplacement versus 12 % for ACrack). Per-class precision, recall and Dice: `results/metrics/canonical/`.

### What the experiments show

* Model size was the only gain larger than seed noise: B5 beat B2 in every run. Learning rate, loss (Dice + BCE), batch size,
  scheduler, 768 px and 50 epochs fell inside the noise (41 runs, `docs/EXPERIMENT_SUMMARY.md`).
* YOLO11m-seg overfits clearly and scores lowest.
* Latency is an A100 number, not a robot number: B5 34 ms, B2 11.6 ms, DeepLabV3+ 5.6 ms.

More figures: `report_confusion_test.png`, `val_pr_curves.png`, `val_failure_summary.png`, `val_predictions.png`,
`val_prob_heatmaps_*.png`, `learning_curves.png`. Error-analysis tables: `results/report/`. Full per-class and seed tables:
`docs/RESULTS_TABLE.md`.

## Limitations

* One run per configuration except B2 and B5 (three seeds); no confidence intervals or significance tests.
* Validation is drawn from the training pool and is optimistic; test is a different pool with a different class mix.
* The test photos were also scored in stage 1 (different models and task, disclosed in `docs/TEST_PROTOCOL.md`).
* 512 px squashed input loses thin-crack detail. No CPU or robot latency and no robot imagery has been evaluated.

## Reproduce

Set `data_root` in `configs/dataset/local.json` (copy `local.example.json`), then:

```bash
pip install -r requirements.txt
python -m pytest tests -q                                  # 23 checks
python -m src.data.segmentation 512                        # cache 512 px photos and masks
python -m src.training.segmentation configs/experiments/seg7_segformer_b2.json   # train one model
python scripts/evaluate_models.py --split val --models seg7_segformer_b2         # score on validation
python scripts/make_results_table.py                       # rebuild the tables above
```

Training ran on a Compute Canada A100 with the Slurm scripts in `cluster/` (placeholders for account and paths; see
`cluster/README.md`). Layout: `docs/REPOSITORY_LAYOUT.md`. Environment: `requirements-lock.txt`.

## Licences and citations

DACL10K: CC BY-NC 4.0. Ultralytics YOLO: AGPL-3.0. segmentation-models-pytorch: MIT. Cite Flotzinger et al., "dacl10k:
Benchmark for Semantic Bridge Damage Segmentation", WACV 2024, and the U-Net, DeepLabV3+, SegFormer and YOLO papers.
