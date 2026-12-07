# Flip test-time augmentation and class-specific thresholds (existing checkpoints, official val)

python scripts/paper/tta_threshold_eval.py [--n N --device cpu --out DIR]   ->  results/tta_threshold/
Models: 19-class models only (standardized protocol). DINOv2-L/14 + UPerNet (best epoch 71 and epoch 80) and, once trained, the 19-class
        SegFormer-B2 / U-Net / DeepLabV3+ baselines at epoch 80 (missing runs are skipped). Every model is scored on all 19 classes AND on the
        7 defect classes, both from the same 19-class output (no separate 7-class model).
Conditions: none = single forward pass (the protocol of the published 49.16 % benchmark: no TTA, threshold 0.5);
            hflip = mean of the sigmoid probabilities of the image and of its horizontally flipped copy (flipped back).
Thresholds (method of scripts/experiments/analyze_models.py, generalised to C classes; probabilities binned in 100 bins):
  0.5 (default); per-class tau tuned on the full val (ORACLE: optimistic, tuned and scored on the same images; an upper bound only);
  per-class tau and one global tau CROSS-FITTED: tuned on a random half of the images, scored on the other half, 20 random splits.
The official val is the only labelled held-out set of these models; every tuned number here is a validation result, not a test result.
Check: none / 0.5 must reproduce each run's training-log mIoU at that epoch (19 classes, and the mean of the 7 defect-class IoUs).
Limitation: the models were trained on all official train images, so no other labelled split exists for tuning thresholds; cross-fitting on
the val is the honest estimate available, and a threshold adopted for deployment must be re-checked on independent data.

| Model | Classes | TTA | mIoU at 0.5 | per-class tau, cross-fitted (mean ± sd) | global tau, cross-fitted | per-class tau, oracle (optimistic) |
|---|---|---|---|---|---|---|
| Matched baseline (+10 epochs), seed 42 | 19 classes | none | 48.51 | 48.45 ± 0.15 | 48.62 | 48.93 |
| Matched baseline (+10 epochs), seed 42 | 19 classes | hflip | 48.77 | 48.86 ± 0.19 | 48.70 | 49.53 |
| Matched baseline (+10 epochs), seed 42 | 7 defect classes | none | 43.58 | 43.38 ± 0.34 | 43.68 | 43.92 |
| Matched baseline (+10 epochs), seed 42 | 7 defect classes | hflip | 44.00 | 43.91 ± 0.35 | 43.88 | 44.51 |
| Defect-aware crops (+10 epochs), seed 42 | 19 classes | none | 48.03 | 47.95 ± 0.17 | 48.06 | 48.58 |
| Defect-aware crops (+10 epochs), seed 42 | 19 classes | hflip | 48.25 | 48.51 ± 0.25 | 48.75 | 49.41 |
| Defect-aware crops (+10 epochs), seed 42 | 7 defect classes | none | 42.53 | 42.29 ± 0.37 | 42.55 | 43.06 |
| Defect-aware crops (+10 epochs), seed 42 | 7 defect classes | hflip | 42.92 | 42.96 ± 0.50 | 43.35 | 43.87 |

Flip TTA minus single pass at threshold 0.5 (paired image bootstrap, 1,000 resamples, 95 %):
| Model | Classes | Δ mIoU (95 % CI) |
|---|---|---|
| Matched baseline (+10 epochs), seed 42 | 19 classes | +0.26 [-0.16, +0.68] |
| Matched baseline (+10 epochs), seed 42 | 7 defect classes | +0.42 [-0.15, +1.13] |
| Defect-aware crops (+10 epochs), seed 42 | 19 classes | +0.23 [-0.22, +0.66] |
| Defect-aware crops (+10 epochs), seed 42 | 7 defect classes | +0.39 [-0.14, +1.01] |
