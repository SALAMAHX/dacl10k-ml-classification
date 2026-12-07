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
| DINOv2-L/14 + UPerNet (best epoch 71) | 19 classes | none | 49.01 | 49.25 ± 0.10 | 49.42 | 49.59 |
| DINOv2-L/14 + UPerNet (best epoch 71) | 19 classes | hflip | 49.07 | 49.76 ± 0.22 | 50.06 | 50.33 |
| DINOv2-L/14 + UPerNet (best epoch 71) | 7 defect classes | none | 44.56 | 44.69 ± 0.25 | 44.97 | 45.19 |
| DINOv2-L/14 + UPerNet (best epoch 71) | 7 defect classes | hflip | 44.79 | 44.95 ± 0.30 | 45.28 | 45.64 |
| DINOv2-L/14 + UPerNet (epoch 80) | 19 classes | none | 48.82 | 49.20 ± 0.11 | 49.31 | 49.53 |
| DINOv2-L/14 + UPerNet (epoch 80) | 19 classes | hflip | 48.91 | 49.62 ± 0.19 | 49.94 | 50.23 |
| DINOv2-L/14 + UPerNet (epoch 80) | 7 defect classes | none | 44.35 | 44.63 ± 0.22 | 44.85 | 45.12 |
| DINOv2-L/14 + UPerNet (epoch 80) | 7 defect classes | hflip | 44.55 | 44.91 ± 0.27 | 45.20 | 45.63 |
| SegFormer-B2 (epoch 80) | 19 classes | none | 42.11 | 42.28 ± 0.14 | 42.39 | 42.79 |
| SegFormer-B2 (epoch 80) | 19 classes | hflip | 42.15 | 42.38 ± 0.18 | 42.65 | 43.06 |
| SegFormer-B2 (epoch 80) | 7 defect classes | none | 38.80 | 38.83 ± 0.38 | 39.06 | 39.51 |
| SegFormer-B2 (epoch 80) | 7 defect classes | hflip | 38.72 | 38.88 ± 0.45 | 39.17 | 39.69 |
| U-Net R50 (epoch 80) | 19 classes | none | 35.68 | 36.02 ± 0.11 | 35.93 | 36.21 |
| U-Net R50 (epoch 80) | 19 classes | hflip | 35.87 | 36.71 ± 0.15 | 36.76 | 37.06 |
| U-Net R50 (epoch 80) | 7 defect classes | none | 34.09 | 34.16 ± 0.18 | 34.22 | 34.42 |
| U-Net R50 (epoch 80) | 7 defect classes | hflip | 34.29 | 34.62 ± 0.29 | 34.71 | 35.02 |
| DeepLabV3+ R50 (epoch 80) | 19 classes | none | 37.36 | 37.70 ± 0.15 | 37.66 | 38.24 |
| DeepLabV3+ R50 (epoch 80) | 19 classes | hflip | 37.60 | 38.21 ± 0.19 | 38.19 | 38.86 |
| DeepLabV3+ R50 (epoch 80) | 7 defect classes | none | 35.40 | 35.20 ± 0.30 | 35.43 | 35.90 |
| DeepLabV3+ R50 (epoch 80) | 7 defect classes | hflip | 35.53 | 35.52 ± 0.35 | 35.66 | 36.35 |

Flip TTA minus single pass at threshold 0.5 (paired image bootstrap, 1,000 resamples, 95 %):
| Model | Classes | Δ mIoU (95 % CI) |
|---|---|---|
| DINOv2-L/14 + UPerNet (best epoch 71) | 19 classes | +0.07 [-0.28, +0.44] |
| DINOv2-L/14 + UPerNet (best epoch 71) | 7 defect classes | +0.24 [-0.16, +0.65] |
| DINOv2-L/14 + UPerNet (epoch 80) | 19 classes | +0.09 [-0.25, +0.44] |
| DINOv2-L/14 + UPerNet (epoch 80) | 7 defect classes | +0.20 [-0.30, +0.70] |
| SegFormer-B2 (epoch 80) | 19 classes | +0.03 [-0.20, +0.27] |
| SegFormer-B2 (epoch 80) | 7 defect classes | -0.09 [-0.43, +0.24] |
| U-Net R50 (epoch 80) | 19 classes | +0.19 [-0.03, +0.42] |
| U-Net R50 (epoch 80) | 7 defect classes | +0.19 [-0.15, +0.53] |
| DeepLabV3+ R50 (epoch 80) | 19 classes | +0.23 [+0.01, +0.48] |
| DeepLabV3+ R50 (epoch 80) | 7 defect classes | +0.13 [-0.28, +0.54] |
