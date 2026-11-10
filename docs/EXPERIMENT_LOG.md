# Experiment log

Chronological record of what was run, what was observed, and what was decided. All runs were done on
2026-10-28 on an Apple M5 Pro (MPS GPU), Python 3.12, torch 2.15.0, torchvision 0.29.2, scikit-learn 1.9.1.
Selection decisions use **validation** only; test numbers are reported but never used for choices.

---

## 0. Safety and setup

* New project created at `~/Desktop/dacl10k_ml_classification`; the existing project
  (`~/Desktop/ML PROJECT 2`) and its dataset were treated as read-only.
* A manifest (size + modification time) of every file in the old project (66,778 files) was saved
  before any work (`results/safety/`) and compared again at the end.
* Separate virtual environment `.venv` (the old project's environment was not touched).

## 1. Data inspection (`scripts/01_eda.py`)

* 6,935 train + 975 validation images with JSON; 1,012 testdev images without labels.
* 0 broken JSON, 0 undecodable images, 0 orphan files; 71 labeled images have zero polygons.
* 19 classes (13 damage, 6 object); 62,325 polygons in total.
* 12 images have EXIF rotation; for 10 of them the JSON size only matches after rotation → always apply `exif_transpose`.
* Exact duplicates: train_3784 = train_3783 (dropped), testdev_0575 = train_3785 (dropped).
* Visual-hash look-alikes: 3 test photos identical in hash to a train/val photo, 37 within 4/64 bits → kept, effect measured later.
* `had_WConccor` flag in 1,219 files, only 42 with a WConccor polygon → possible incomplete labels.
* Binary target = exactly `Crack`: 24.9% of train/val, 26.1% of test. 264 photos have only ACrack (→ 0).
* 84% of photos have ≥ 2 classes → multilabel formulation.
* Label conversion verified against raw JSON text for 300 files × 19 classes: 0 mismatches.

## 2. Classical baselines (`scripts/02_classical_ml.py`)

Features: 128×128 grey → mean, std, Canny edge density, Sobel strength + HOG (9 orientations,
16-px cells, 2×2 blocks) = 1,768 numbers. Extraction: 18 s for 7,909 photos (4 processes).

| model | setting tried (val F1) | chosen | test F1 |
|---|---|---|---|
| majority class | – | – | 0.000 |
| logistic regression (balanced) | C = 1e-4 (0.390), 1e-3 (0.390), 1e-2 (0.386), 0.1 (0.374) | C = 1e-4 | 0.405 |
| random forest, 300 trees (balanced) | min_samples_leaf = 1 (0.066), 5 (0.131), 20 (0.233) | 20 | 0.225 |

Observation: the 4 simple features barely separate the classes; the random forest ranks photos better
than logistic regression (ROC-AUC 0.63 vs 0.60) but rarely predicts "crack" at threshold 0.5.
Note: the best C sits at the edge of the grid; val F1 was flat (0.390) between 1e-4 and 1e-3.

## 3. ResNet-18 binary: learning-rate comparison (`configs/binary_*.json`)

Common: ImageNet weights, 224×224, batch 32, AdamW (weight decay 1e-4), BCEWithLogitsLoss with
pos_weight ≈ 3.0, seed 42, early stopping on val F1.

| run | trained | lr (backbone / head) | best epoch / run | val F1 | time |
|---|---|---|---|---|---|
| binary_frozen_lr1e-3 | head (513) | – / 1e-3 | 5 / 11 | 0.491 | 41 s (incl. 39 s feature caching) |
| binary_frozen_lr3e-4 | head | – / 3e-4 | 10 / 16 | **0.493** | 3 s |
| binary_frozen_lr1e-4 | head | – / 1e-4 | 9 / 15 | 0.489 | 2 s |
| binary_finetune_lr3e-4 | all (11.2 M) | 3e-4 / 3e-3 | 1 / 4 | 0.472 | 99 s |
| binary_finetune_lr1e-4 | all | 1e-4 / 1e-3 | 1 / 4 | 0.514 | 100 s |
| binary_finetune_lr3e-5 | all | 3e-5 / 3e-4 | 2 / 5 | **0.529** | 153 s |

Observations:
* Frozen head: the learning rate barely matters (0.489–0.493); train/val losses stay close (no overfitting, capacity-limited).
* Fine-tuning: smaller backbone learning rate is better. All fine-tuning runs overfit fast: e.g. lr 3e-5 reached
  95.5% train accuracy by epoch 5 while val loss rose from 0.87 to 1.46.

**Decision:** best fine-tuning setting = backbone 3e-5 / head 3e-4; reuse it for the next experiments.

## 4. Improvement attempt: resolution + augmentation

Hypothesis (from EDA: cracks cover a median of 0.8% of a photo; and from the overfitting above):
a higher input resolution and stronger augmentation should help.

| run | change | best epoch / run | val F1 | test F1 | time |
|---|---|---|---|---|---|
| binary_finetune_lr3e-5_384px_strongaug | 384 px; h+v flips, ±20% brightness/contrast | 3 / 6 | 0.526 | 0.568 | 27.7 min |

Observation: overfitting is slower (train accuracy 0.79 after 3 epochs vs 0.86), but validation F1 did
**not** improve (0.526 vs 0.529). On test it is better (F1 0.568, PR-AUC 0.613 vs 0.553). By our
pre-declared rule (val F1) it is **not** selected. Status: inconclusive, needs repeated seeds.
Epoch times varied from 79 s to 439 s because the machine was swapping heavily (about 22 GB swap in use).

## 5. Evaluation of the selected binary models (`scripts/03_resnet_binary.py`)

| model (test) | F1 @0.5 | F1 @val-chosen threshold | F1 without 37 look-alikes |
|---|---|---|---|
| frozen ResNet-18 | 0.511 | 0.510 (t = 0.46) | 0.513 |
| fine-tuned ResNet-18 (selected) | 0.528 | 0.522 (t = 0.58) | 0.529 |
| fine-tuned, 384 px + strong aug | 0.568 | 0.546 (t = 0.38) | 0.570 |

Error analysis (selected model, test):
* recall by crack-area quarter: 0.52 → 0.67 → 0.76 → 0.78 (smallest → largest): small cracks are missed;
* false-positive rate on no-crack photos: 0.16 without other damage, 0.40 with Spalling, 0.33 with
  Weathering, 0.37 with JTape/EJoint, 0.47 with ACrack.

## 6. Multilabel (19 classes) (`scripts/04_multilabel_classification.py`)

Per-class pos_weight = #neg / #pos (1.0 for Rust … 26.4 for WConccor). Early stopping on val macro F1 @0.5.
Per-class thresholds chosen on val and stored in the checkpoint.

| run | val macro F1 @0.5 | best epoch / run | time |
|---|---|---|---|
| multilabel_frozen_lr3e-4 | 0.456 | 17 / 23 | 6 s |
| multilabel_finetune_lr3e-5 | **0.542** | 7 / 10 | 445 s |

Test (fine-tuned): micro F1 0.591 → 0.601 with val thresholds; macro F1 0.535 → 0.538; mean AP 0.567;
exact match 0.06–0.07. Best AP: Rust 0.85, PEquipment 0.83, Spalling 0.80. Worst: WConccor 0.13,
Rockpocket 0.19, Wetspot 0.39, ACrack 0.39. Crack AP identical to the binary model (0.553).

## 7. Inference checks (`scripts/05_inference.py`)

* Reloaded checkpoint, single-image CPU path vs batched GPU path: max probability difference 1.1e-6 → passed.
* `src/predict.py` CLI ran on a test photo and wrote a visualization.
* Simulated 640×480 RealSense-style array through `predict_array`: code path works (no accuracy claim).

## 8. Issues met

* A finished training process hung at exit (idle persistent DataLoader workers on macOS) → stopped it
  manually; `run_experiment` now deletes its loaders explicitly at the end.
* The first improvement config used backbone lr 1e-4; it was replaced before running by the val-best 3e-5.

## Not done (and why)

* Multiple seeds per configuration: time budget; recommended next.
* Segmentation (U-Net / SegFormer): out of scope by design; see `THESIS_EXTENSION.md`.
* UGV evaluation: no labelled UGV images exist yet.

---

## Segmentation stage and the 2026-11 audit (added 2026-11-05)

This log was written for the classification stage. The segmentation work is recorded elsewhere, from the saved files:

| what | where |
|---|---|
| every segmentation run (41 rows: config, checkpoint hash, scores, provenance) | `results/experiment_registry.csv` |
| history and corrections of the earlier claims | `docs/EXPERIMENT_AUDIT.md` |
| data, splits, label semantics | `docs/DATASET_AUDIT.md` |
| how every score is computed; reproduction; latency | `docs/METRIC_AUDIT.md` |
| overfitting / learning curves | `docs/TRAINING_AUDIT.md` |
| comparisons, seeds, B2 versus B5 | `docs/EXPERIMENT_SUMMARY.md` |
| final model choice and the locked test protocol | `docs/FINAL_SELECTION.md`, `docs/TEST_PROTOCOL.md` |
| report table | `docs/RESULTS_TABLE.md` (generated) |

Nov 4-5, 2026 on Narval (A100 40 GB): four baselines, 29 scored search runs (the last, SegFormer-B4 at 768 px, finished at 15:56 on Nov 5), 4 seed repeats and
4 cancelled runs; classification-stage numbers were carried over from the Mac and could not be re-verified on the cluster.
