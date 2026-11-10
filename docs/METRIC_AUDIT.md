# Metric audit (Phase 3)

> Code paths in this document are those at audit time (before the 2026-11-05 restructure); `docs/REPOSITORY_LAYOUT.md` maps each old path to its new location.

Code read: `src/seg_metrics.py`, `src/seg_evaluate.py`, `src/seg_train.py::evaluate`, `src/yolo_seg.py::evaluate_split`,
`src/seg_posthoc.py`. New canonical code: `src/evaluation/metrics.py`, `src/evaluation/instances.py`,
`scripts/evaluate_models.py`; tests: `tests/test_metrics.py` (11 known-answer tests, all pass; the whole suite is
23 tests).

## 1. How the previously reported numbers were computed (verified in code)

| aspect | U-Net, DeepLabV3+, SegFormer | YOLO11m-seg |
|---|---|---|
| input | cached photo squashed to 512 x 512, ImageNet-normalised | the same cached 512 x 512 JPEG, Ultralytics preprocessing |
| output to score | `sigmoid(logits)`, one map per class | instances with confidence >= 0.25 (not tuned), masks binarised at 0.5, **merged per class with a maximum (logical OR)**; classes are not made exclusive |
| decision rule | probability >= 0.5 for every class (not tuned) | as above |
| ground truth | polygons drawn at 512 x 512 | same |
| counting | true/false positives and false negatives are **summed over all pixels of all 1,041 validation photos first**; IoU = tp/(tp+fp+fn) per class, then averaged | identical counter (`PixelCounter`) |
| mIoU | unweighted mean of the 7 class IoUs (`nanmean`) | same |
| Dice | per-class Dice from the same dataset-level counts, then the plain mean of the 7 classes | same |
| absent classes | all 7 classes occur in val and in test, so the NaN rule never fires | same |
| background | not a class; there is no background IoU | same |
| resizing back to the photo | **none**: scoring is done at 512 x 512 | same |
| native YOLO mAP | not used for the comparison | `results.csv` has box/mask mAP, kept only for its own curves |

What this means:

* The reported mIoU is a **dataset-level** IoU, not an average of per-image IoUs. This is the correct definition and it is
  covered by a unit test (`test_counts_are_pooled_over_the_dataset_not_averaged_per_image`).
* YOLO is **not** compared through instance mAP; it is converted to semantic masks and scored like the others.
* The one departure from the specification is the **resolution**: scoring at 512 x 512 instead of at the original
  photo size. Section 3 adds the original-resolution protocol and reports both.
* The per-epoch "validation mIoU" in the training logs uses the same counter, so the best-epoch selection and the final
  score agree exactly (a re-evaluation reproduces the logged best value).

## 2. The canonical scorer

`src/evaluation/metrics.py::SegmentationMetrics`, used for every model family and every split.

| policy | rule |
|---|---|
| label representation | one yes/no map per class; pixels may carry several classes |
| accumulation | tp, fp, fn, tn per class summed over the whole split; scores computed once at the end |
| macro mIoU / Dice | unweighted mean over the classes with a defined score |
| class absent from truth and prediction | undefined (NaN), excluded from the mean and listed in `classes_excluded` |
| class absent from truth but predicted | IoU 0 (false alarms are penalised) |
| precision / recall with an empty denominator | NaN, left out of the means |
| background | not a class, never scored; pixels of the other 12 DACL10K classes count as negatives |
| extra numbers (always labelled) | micro IoU/Dice with all classes pooled; frequency-weighted IoU |
| confusion matrix | per-class 2 x 2 counts, plus a **co-occurrence matrix** (truth class + background against predicted class + background). A pixel with several labels counts in every row and column that applies, so it is not a partition of the pixels. |
| decision rule | per-class probability threshold (default 0.5); thresholds may only be chosen on validation and frozen before test |
| resizing | the scorer never resizes. The caller upsamples probabilities bilinearly to the ground-truth size. |

Unit tests (`tests/test_metrics.py`) with hand-computed answers: perfect prediction; class absent everywhere;
false alarm on an absent class; misses only; overlapping labels; pooled versus per-image averaging (0.501 vs 0.75);
micro and frequency-weighted values; per-class thresholds; **exact agreement with the legacy `PixelCounter` on random
data** (same mIoU and identical tp/fp/fn); the co-occurrence matrix; and the YOLO instance conversion (same-class masks
merged, different classes left overlapping, low-confidence instances dropped).

## 3. Two protocols, one pass (`scripts/evaluate_models.py`)

Every model receives the identical 512 x 512 network input.

* **cached512** reproduces the legacy protocol (prediction and truth both at 512 x 512). Purpose: prove that the new
  scorer and loader return the previously reported numbers.
* **original** upsamples the probabilities (bilinear) to each photo's original width and height and compares them with
  polygons drawn at that size (largest photo 6,000 x 5,152). This is the protocol to quote in the report. For YOLO the
  binary masks are upsampled the same way and thresholded at 0.5.

The test split is refused unless `--confirm-test` is passed.

## 4. Re-evaluation of the existing validation checkpoints (done)

Slurm job `canon_val` (6 min 57 s on one A100), 12 checkpoints on all 1,041 validation photos:
`scripts/evaluate_models.py`, then `scripts/summarize_canonical.py` (tables below are generated into
`results/metrics/canonical_comparison.md`). Raw output: `results/metrics/canonical/val/` (per-class CSVs, co-occurrence
matrices, `canonical_summary.json`).

### 4.1 The canonical scorer reproduces every reported number

At 512 x 512 the new scorer gives the same mIoU and Dice as the numbers reported earlier for all 12 checkpoints; the
largest difference is 4.3e-06 in mIoU (GPU floating-point noise). **The previously reported validation scores are
reproducible, and the metric definition (dataset-level pooled IoU, threshold 0.5, absent-class rule) is confirmed.**

### 4.2 Scoring at the original photo size changes every number, not the ranking

| run | reported mIoU | canonical, 512 px | abs. difference | canonical, original size | change | reported Dice | canonical Dice 512 | canonical Dice original |
|---|---|---|---|---|---|---|---|---|
| unet_resnet50 | 0.3328 | 0.3328 | 3.8e-06 | 0.3582 | +0.0254 | 0.4855 | 0.4855 | 0.5075 |
| unet_adamw6e-5_dec10 | 0.3359 | 0.3359 | 4.3e-06 | 0.3589 | +0.0230 | 0.4872 | 0.4872 | 0.5082 |
| deeplabv3plus_resnet50 | 0.3632 | 0.3632 | 3.9e-06 | 0.3924 | +0.0292 | 0.5155 | 0.5155 | 0.5406 |
| deeplab_adam1e-4_dicebce | 0.3659 | 0.3659 | 3.2e-06 | 0.3986 | +0.0327 | 0.5149 | 0.5149 | 0.5440 |
| segformer_b2 | 0.4055 | 0.4055 | 2.1e-06 | 0.4385 | +0.0329 | 0.5559 | 0.5559 | 0.5829 |
| b2_baseline_seed7 | 0.3808 | 0.3808 | 2.2e-07 | 0.4297 | +0.0489 | 0.5286 | 0.5286 | 0.5724 |
| b2_baseline_seed123 | 0.3928 | 0.3928 | 1.5e-07 | 0.4262 | +0.0334 | 0.5443 | 0.5443 | 0.5716 |
| b5_adamw6e-5_dec10 | 0.4141 | 0.4141 | 1.3e-06 | 0.4453 | +0.0312 | 0.5657 | 0.5657 | 0.5920 |
| b5_adamw6e-5_dec10_seed7 | 0.4124 | 0.4124 | 2.5e-06 | 0.4526 | +0.0402 | 0.5653 | 0.5653 | 0.5966 |
| b5_adamw6e-5_dec10_seed123 | 0.4089 | 0.4089 | 3.5e-07 | 0.4524 | +0.0435 | 0.5618 | 0.5618 | 0.5974 |
| yolo7_yolo11m | 0.2734 | 0.2734 | 0.0e+00 | 0.2973 | +0.0239 | 0.4032 | 0.4032 | 0.4347 |
| yolo7_adamw5e-4_cos | 0.2778 | 0.2778 | 0.0e+00 | 0.3034 | +0.0255 | 0.4084 | 0.4084 | 0.4422 |

Largest absolute difference, 512 px canonical vs reported: mIoU 4.3e-06; any per-class IoU 1.0e-04 (the reported per-class values are rounded to 4 decimals).

### Three-seed statistics under both protocols (validation)

| configuration | protocol | seed 42 | seed 7 | seed 123 | mean | sample std |
|---|---|---|---|---|---|---|
| SegFormer-B2 | cached512 | 0.4055 | 0.3808 | 0.3928 | 0.3930 | 0.0124 |
| SegFormer-B2 | original | 0.4385 | 0.4297 | 0.4262 | 0.4315 | 0.0063 |
| SegFormer-B5 | cached512 | 0.4141 | 0.4124 | 0.4089 | 0.4118 | 0.0027 |
| SegFormer-B5 | original | 0.4453 | 0.4526 | 0.4524 | 0.4501 | 0.0041 |

B5 minus B2, cached512: +0.0086, +0.0316, +0.0161 (mean +0.0188); lowest B5 0.4089 vs highest B2 0.4055

B5 minus B2, original: +0.0068, +0.0229, +0.0262 (mean +0.0186); lowest B5 0.4453 vs highest B2 0.4385

### Per-class IoU of the five final models, original-size protocol (validation)

| class | U-Net | DeepLabV3+ | SegFormer-B2 | SegFormer-B5 | YOLO11m-seg |
|---|---|---|---|---|---|
| Crack | 0.259 | 0.275 | 0.310 | 0.283 | 0.288 |
| ACrack | 0.512 | 0.589 | 0.655 | 0.698 | 0.429 |
| Efflorescence | 0.432 | 0.478 | 0.533 | 0.521 | 0.407 |
| Rust | 0.429 | 0.462 | 0.492 | 0.521 | 0.396 |
| Cavity | 0.055 | 0.059 | 0.059 | 0.105 | 0.078 |
| Spalling | 0.482 | 0.499 | 0.555 | 0.547 | 0.427 |
| ExposedRebars | 0.337 | 0.384 | 0.464 | 0.442 | 0.055 |
| **macro mIoU** | **0.358** | **0.392** | **0.438** | **0.445** | **0.297** |
| macro Dice | 0.507 | 0.541 | 0.583 | 0.592 | 0.435 |
| frequency-weighted IoU | 0.444 | 0.484 | 0.534 | 0.544 | 0.397 |
| micro IoU (pooled) | 0.424 | 0.458 | 0.506 | 0.536 | 0.398 |
| macro precision / recall | 0.55 / 0.49 | 0.56 / 0.56 | 0.60 / 0.59 | 0.64 / 0.56 | 0.56 / 0.38 |

Ranking at 512 px: SegFormer-B5 > SegFormer-B2 > DeepLabV3+ > U-Net > YOLO11m-seg
Ranking at original size: SegFormer-B5 > SegFormer-B2 > DeepLabV3+ > U-Net > YOLO11m-seg

Reading the tables:

* **Every model scores higher at the original size**, by +0.023 to +0.049 mIoU (+0.020 to +0.043 Dice). The ranking of
  the five architectures is identical under both protocols, and the B5 minus B2 difference is unchanged (+0.0188 at
  512 px, +0.0186 at original size). The size of the shift differs between runs (+0.023 to +0.049), so it is not a
  constant offset.
* **The reason for the shift has not been isolated.** Hypotheses, none tested: the 512 px masks are drawn with the polygon
  outline included, which widens thin structures by about a pixel at 512 px, a larger relative effect than at full size;
  and a 512 px grid places boundaries only to the nearest pixel of a squashed image. Section 5 of DATASET_AUDIT shows the
  512 px mask is 93-99.7 % IoU-consistent with a full-resolution mask, so the effect is plausibly boundary-related.
* **Seed noise depends on the protocol.** B2's three-seed std falls from 0.0124 (512 px) to 0.0063 (original size);
  B5's rises from 0.0027 to 0.0041. With n = 3 neither is a precise estimate. In both protocols every B5 run scores above
  every B2 run.
* The selection rule in FINAL_SELECTION.md was written in terms of the 512 px numbers. At original size the tuned-versus-
  baseline gains are U-Net +0.0007, DeepLabV3+ +0.0062, YOLO +0.0061, all below the 0.0124 threshold and also not above
  the smaller 0.0063 spread, so the selection does not change with either protocol.
* **The validation shift did not reproduce on the test split.** On test, original size minus 512 px is
  -0.002 (YOLO), +0.002 (SegFormer-B2), +0.004 (DeepLabV3+), +0.017 (U-Net) and +0.017 (SegFormer-B5), against +0.024 to
  +0.033 on validation (docs/RESULTS_TABLE.md, Table 2). So "the original-size protocol scores about 0.03 higher" is **not a
  general property of the protocol**; it is specific to the validation photos, and its cause is unknown. The ranking is the
  same under both protocols on both splits.
* **Quote the original-size numbers in the report** and show the 512 px numbers next to them, labelled, because all
  earlier summaries used the 512 px protocol.
* The per-class table above is for the **single seed-42 checkpoints**. Do not read per-class differences between B2 and B5
  from it: B2 seed 42 is the luckiest B2 run. For the main thesis class, Crack, SegFormer-B2 (0.310) is ahead of B5
  (0.283) in that table, whereas the three-seed means at 512 px put B5 slightly ahead (0.293 vs 0.282): Crack does not
  separate the two models.
* Precision exceeds recall for most models (B5 0.64 / 0.56; U-Net 0.55 / 0.49), and YOLO has the lowest recall
  (0.38). That pattern suggests a probability threshold below 0.5 might help, which is why post-hoc thresholds exist
  (EXPERIMENT_AUDIT section 5); it is not part of the locked protocol.

## 5. Latency (not an accuracy metric, but reported next to it)

* `measure_speed` (used for the earlier numbers) times a forward pass with **random input at 512 x 512, batch 1**, 10
  warm-up runs, 50 timed runs, CUDA-synchronised, **median**. The procedure is sound, but it covers the network only.
* **The earlier numbers were inconsistent for the larger models**: B5 33.2 ms (`seg_evaluate`) against 56.6 ms
  (`seg_posthoc`); B4 26.6 against 45.0 ms; B2 11.7 against 11.6 ms.
* **Cause: shared nodes.** While the canonical evaluation job ran, `ps` on its node showed another user's training
  process. Cluster GPU nodes are shared, so timing depends on what else is running.
* **Clean re-benchmark (`scripts/benchmark_inference.py`, job `benchmark`)**: the GPU reported 0 % utilisation and 4 MiB
  in use before the run; 30 warm-up passes, then 200 passes timed with CUDA events; two rounds per model. Spread inside a
  model is at most 0.4 ms (std) and the two rounds agree to 0.1 ms. See EXPERIMENT_SUMMARY and
  `results/metrics/benchmark_inference.json`. **The clean values agree with the first set of numbers** (B5 34.0 ms vs
  33.2 ms; B2 11.6 vs 11.7 ms); the 56.6 ms and 45.0 ms values from `seg_posthoc` were the contended measurements and
  should not be quoted.
* All timings are A100 numbers, not UGV numbers. The end-to-end figures exclude JPEG decoding and the device-to-host copy
  of the masks.
