# Training and overfitting audit (Phase 4)

> Code paths in this document are those at audit time (before the 2026-11-05 restructure); `docs/REPOSITORY_LAYOUT.md` maps each old path to its new location.

Sources: `src/seg_train.py`, `src/yolo_seg.py`, `src/seg_data.py`, every `configs/*.json` used, each run's
`results/logs/*_history.csv` (YOLO: `results/yolo/<run>/results.csv` and `args.yaml`), Slurm logs.
Computed by `scripts/audit_training.py` into `results/metrics/training_audit.csv` (37 scored runs) and the figures
`results/figures/learning_curves.{png,pdf}` and `val_miou_vs_epoch.{png,pdf}`.

## 1. What was actually used (verified)

| | U-Net, DeepLabV3+ | SegFormer B2 / B4 / B5 | YOLO11m-seg |
|---|---|---|---|
| library | segmentation-models-pytorch 0.6.0 | same | Ultralytics 8.4.202 |
| pretrained weights | ResNet-50 **ImageNet** encoder, decoder random | MiT-B2/B4/B5 **ImageNet** encoder, decoder random | **COCO** `yolo11m-seg.pt` (whole network) |
| freezing | none: every parameter is trained | none | none |
| optimizer (baseline) | Adam, lr 1e-4 | same | `auto` -> AdamW, lr 0.000909 (chosen by Ultralytics from the class count) |
| optimizer (tuned) | AdamW 6e-5 / 1e-4 / 1.2e-4, weight decay 0.01, optional decoder lr x10 | same | AdamW 1e-4 / 3e-4 / 5e-4 / 9e-4 |
| schedule | 2 warm-up epochs, cosine to ~0 (plateau variant: halve on stall) | same | 3 warm-up epochs, linear to 1 % (cosine in one variant) |
| loss | multilabel **Dice** (BCE weight 1 in one variant) | same | YOLO box + segmentation + class + DFL |
| batch size | 8 (16 in one variant); `drop_last` on | 8 (16 in one variant) | 16 (8 / 32 in variants) |
| effective batch | = batch size (no accumulation) | same | same (Ultralytics nominal batch 64 only rescales weight decay) |
| resolution | 512 (768 in some) | 512 (768 in some) | 512 (768 in one) |
| epochs | 30 baseline, 40 tuned | 30 baseline, 40 / 50 tuned | 100 |
| augmentation | flips (L-R and up-down) + brightness/contrast | same | Ultralytics default: mosaic (off for the last 10 epochs), scale 0.5, L-R flip, colour jitter |
| precision | FP32 | FP32 | **automatic mixed precision** (`amp: true`) |
| weight decay | 0 (Adam) / 0.01 (AdamW) | same | 0.0005 (0.005 in one variant) |
| dropout | none (U-Net), 0.5 (DeepLabV3+, built in) | 0 (+ stochastic depth in the encoder) | 0 |
| seed | `random`, `numpy`, `torch` seeded with 42; no `cudnn.deterministic`, so GPU maths can differ slightly between reruns | same | seed 42, `deterministic: true` |
| model selection | the epoch with the best **validation mIoU** is saved as `<name>.pt` and is the checkpoint evaluated | same | `best.pt` by Ultralytics' fitness on the validation set (mask/box mAP combination), not by mIoU |

**Leakage checks.**

* The training loader is built from `subset_stems(table, "train")` only; the validation loader from `"val"`. The test
  subset is never read by any training or tuning code: the only place `test` appears in the semantic code is the optional
  `--split` flag of the evaluator, and **no file with `_test_` in its name exists under `results/metrics/`**.
* YOLO's dataset folder contains an `images/test` directory (it is written for convenience), but training uses only the
  `train` and `val` entries of `data.yaml`. Validation data therefore never enters training for any model. It **is**
  used for choosing the best epoch and, in the tuning runs, for choosing settings, which is why validation scores are
  optimistic (the test split exists to correct this).
* Pretrained weights were trained on ImageNet or COCO, not on DACL10K.

## 2. What the learning curves show

Rules (thresholds stated so they can be challenged): a run is labelled an **overfitting signature** only if its validation
loss ends >= 0.01 above its own minimum, at least 5 epochs after that minimum, while its train loss over the same window
fell by >= 0.01. Having the best validation epoch before the last epoch is **not** treated as overfitting: with a
cosine schedule and epoch-to-epoch noise of 0.002-0.012 mIoU, the maximum over epochs usually falls before the end.

| group | runs | overfitting signature | what the curves show |
|---|---|---|---|
| U-Net, DeepLabV3+, SegFormer (semantic, Dice loss) | 29 | **0 of 29** | Validation loss rises at most 0.0098 above its minimum (median 0.004) while train loss keeps falling. The final validation score is a median 0.004 below the best epoch (worst 0.013). |
| YOLO11m-seg | 8 | **8 of 8** | Validation segmentation loss rises 0.11-0.33 above its minimum (reached at epoch 27-63 of 100) while train loss falls 0.43-0.86; mask mAP stays flat. Because `best.pt` is picked by validation fitness, the evaluated model is not the overfit last epoch. |

### Train versus validation loss in the semantic models

The training loss ends well below the validation loss in every run (median 0.14 lower; B5 0.23 against 0.41, B2 0.30
against 0.41). So there is a **large train-validation gap**, but the **validation loss and validation mIoU flatten
instead of getting worse**. In plain terms: the networks keep fitting the training photos more and more closely, with
no measurable gain on unseen photos after roughly epoch 20-30, and without a clear loss of accuracy either. Caution when
reading the gap: the training loss is a running mean with augmentation on, the validation loss is measured in
evaluation mode on unaugmented photos, so the two are not a clean generalisation gap.

## 3. The other explanations

| possibility | evidence | verdict |
|---|---|---|
| **actual overfitting** | YOLO: clear, all 8 runs. Semantic models: no signature by the rule above; wide train/val gap with flat validation. | YOLO yes; semantic models "diminishing returns", not degradation |
| **underfitting / too few epochs** | U-Net and DeepLabV3+ baselines (30 epochs) had their best epoch at epoch 30. But the 40-epoch controls of the same recipe scored **lower** (U-Net 0.3282 vs 0.3328; DeepLabV3+ 0.3569 vs 0.3632). The cosine schedule is stretched in the longer run, so this is not a pure test of "more epochs". | not supported: more epochs did not help |
| **optimisation instability** | Early epochs jump by up to ~0.03 mIoU (for example the B5 50-epoch run fell to 0.315 at epoch 10, then recovered). In the last 10 epochs the epoch-to-epoch std is a median 0.004 (max 0.012: the 30-epoch U-Net and DeepLabV3+ baselines). | mild; settles as the learning rate decays |
| **class imbalance** | foreground is 8.7 % of pixels; but the worst class for SegFormer is Cavity (0.87 % of pixels, 1,025 training photos), not the rarest ExposedRebars (0.14 %), which SegFormer scores 0.42. | imbalance alone does not explain the per-class pattern |
| **data or label problems** | Cavity has by far the most polygons of the seven classes (9,271 over 1,025 photos, about 9 per photo) and is the worst class for every model (IoU 0.05-0.14); Crack is thin (0.34 % of pixels) and loses width at 512 px. | **hypothesis only**: fragmented or inconsistent Cavity annotation and the 512 px squash are plausible causes; neither has been tested. A label review of Cavity would be the test. |
| **normal validation noise** | B2 repeated with three seeds: 0.4055, 0.3808, 0.3928 (std 0.012); B5: std 0.003. | the dominant explanation for most small differences |

## 4. Are the earlier claims supported?

| claim | evidence | verdict |
|---|---|---|
| "longer training often failed to improve validation performance" | 40-epoch controls for U-Net and DeepLabV3+ scored below their 30-epoch baselines; B5 at 50 epochs (0.4001) is below all three 40-epoch B5 runs (0.4089-0.4141) | **supported**: no run improved with more epochs. Each is a single run, and the schedule length changes with the epoch count. |
| "50 epochs makes B5 overfit" (said in an earlier project status) | B5-50: validation loss rises only 0.007 above its minimum (below the 0.01 threshold); its best epoch (18) is an early noisy peak; it ends 0.007 below its best, like the 40-epoch runs (0.001-0.010) | **not supported.** The 50-epoch run is not better; it is not shown to be overfitting. |
| "768 px helps" | B2 at 768: 0.4026 vs 0.3928 for the same recipe at 512 (+0.010, inside one seed std of 0.012). B4 at 768 (finished): best 0.4028 at epoch 23 vs 0.4044 at 512 (-0.002) | **not supported** |
| "learning rate, loss, batch size matter" | all six B2 variants lie inside the baseline seed band (0.393 +/- 0.012); U-Net, DeepLabV3+ and YOLO gain +0.003 to +0.004 as the best of 6-7 tries | **not supported**; differences are within noise |
| "bigger model helps" | B5 beats B2 with every seed (see EXPERIMENT_SUMMARY) | **supported** for B5 over B2, three seeds each |

## 5. Caveats

* Single runs for everything except B2 and B5.
* Validation mIoU of the best epoch is an upward-biased estimate (maximum over 30-50 noisy epochs, on the set used for
  selection). The held-out test split is the correction.
* The overfitting rule above is one reasonable choice; the full per-run numbers are in `training_audit.csv`.
