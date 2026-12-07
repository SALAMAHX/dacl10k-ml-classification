# Higher-resolution and patch-based inference (thin cracks, small defects)

Inference only: no training, no architectural change, the trained weights are used as they are. Pre-registered design (fixed before any result
is seen; every condition is reported, none is selected on the official val):

Models: 19-class models only (standardized protocol: trained at 640 x 640 squash, h-flip + CutMix, no scale augmentation), fixed epoch 80:
  DINOv2-L/14 + UPerNet (primary). All 19 output channels are scored; mIoU 7 = the 7 defect classes of the same output.
Conditions (the image is always squashed to a square, as in training; source pixels from the original image, cv2.INTER_AREA when shrinking,
INTER_LINEAR when enlarging; 61 % of val images have a short side < 1,280 px, so 1,280 partly upsamples):
  whole640    whole image at 640 (the training scale; the reference)
  whole960    whole image at 960 (objects 1.5x larger than in training)
  whole1280   whole image at 1,280 (2x)
  tiles1280   1,280 image cut into 640 x 640 tiles, stride 320 (3 x 3 tiles, 50 % overlap), probabilities blended with a 2-D Hann window:
              each tile has the training input size, but objects are 2x larger and each tile sees a quarter of the scene
  fuse        mean of the whole640 and tiles1280 probabilities (global context + local detail)
Scoring: two ground-truth grids, both rasterised from the original polygons:
  1280 grid (primary for thin cracks / small regions: label detail lost at 640 is kept)  and  640 grid (= every other report; probabilities
  area-downsampled). Every condition is brought to the grid by bilinear up- or area down-sampling of its probabilities; threshold 0.5.
Endpoints (all reported): mIoU 19, mIoU 7 and per-class IoU / precision / recall; crack centre-line recall by label width (bins in px of the 640 grid,
2-px tolerance scaled with the grid); thin-crack recall (<= 3 px); crack clDice and fragments; detection of label regions by size and false-
positive regions per 100 images; seconds per image. Paired image bootstrap of each condition minus whole640 (mIoU 19, mIoU 7, Crack IoU).
Check: whole640 on the 640 grid must reproduce each model's training-log mIoU 19 (same images, same resize as the cache).
Caveat: the official val is the only held-out set for these models (they were trained on all train images), so a condition that looks best
here is not yet validated; adopting one needs confirmation on independent data.

## 1280 x 1280 ground truth (IoU %, threshold 0.5)
| Model | Condition | mIoU 19 | mIoU 7 | Crack | ACrack | Efflorescence | Rust | Cavity | Spalling | ExposedRebars | Thin-crack recall | Crack clDice | s / image |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2-L/14 + UPerNet (epoch 80) | whole640 | 48.83 | 44.35 | 32.07 | 56.81 | 43.42 | 50.75 | 24.17 | 47.44 | 55.79 | 41.80 | 0.589 | 0.254 |
| DINOv2-L/14 + UPerNet (epoch 80) | whole960 | 47.22 | 42.08 | 32.58 | 52.74 | 40.43 | 49.66 | 22.05 | 45.74 | 51.35 | 50.82 | 0.612 | 0.133 |
| DINOv2-L/14 + UPerNet (epoch 80) | whole1280 | 44.90 | 38.60 | 30.57 | 46.83 | 37.96 | 46.65 | 15.03 | 44.31 | 48.82 | 48.88 | 0.592 | 0.257 |
| DINOv2-L/14 + UPerNet (epoch 80) | tiles1280 | 41.50 | 38.36 | 32.86 | 40.51 | 38.99 | 47.07 | 17.39 | 42.27 | 49.44 | 63.25 | 0.616 | 0.387 |
| DINOv2-L/14 + UPerNet (epoch 80) | fuse | 45.93 | 42.53 | 32.67 | 48.57 | 41.07 | 50.03 | 22.59 | 47.21 | 55.55 | 49.10 | 0.613 | 0.641 |

Condition minus whole640 (paired image bootstrap, 95 %)
| Model | Condition | Δ mIoU 19 | Δ mIoU 7 | Δ Crack IoU |
|---|---|---|---|---|
| DINOv2-L/14 + UPerNet (epoch 80) | whole960 | -1.61 [-2.33, -0.93] | -2.27 [-3.81, -0.92] | +0.52 [-1.17, +2.20] |
| DINOv2-L/14 + UPerNet (epoch 80) | whole1280 | -3.93 [-4.90, -2.88] | -5.76 [-7.66, -3.66] | -1.50 [-3.64, +0.63] |
| DINOv2-L/14 + UPerNet (epoch 80) | tiles1280 | -7.33 [-8.58, -5.91] | -5.99 [-7.84, -3.64] | +0.79 [-1.40, +3.32] |
| DINOv2-L/14 + UPerNet (epoch 80) | fuse | -2.90 [-3.76, -1.99] | -1.82 [-2.92, -0.60] | +0.60 [-0.38, +1.71] |

## 640 x 640 ground truth (IoU %, threshold 0.5)
| Model | Condition | mIoU 19 | mIoU 7 | Crack | ACrack | Efflorescence | Rust | Cavity | Spalling | ExposedRebars | Thin-crack recall | Crack clDice | s / image |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2-L/14 + UPerNet (epoch 80) | whole640 | 48.82 | 44.35 | 32.24 | 56.79 | 43.36 | 50.76 | 24.08 | 47.30 | 55.93 | 42.17 | 0.591 | 0.254 |
| DINOv2-L/14 + UPerNet (epoch 80) | whole960 | 47.22 | 42.04 | 32.58 | 52.71 | 40.37 | 49.66 | 21.94 | 45.62 | 51.37 | 51.16 | 0.612 | 0.133 |
| DINOv2-L/14 + UPerNet (epoch 80) | whole1280 | 44.80 | 38.43 | 30.33 | 46.79 | 37.83 | 46.56 | 14.94 | 44.10 | 48.47 | 49.31 | 0.593 | 0.257 |
| DINOv2-L/14 + UPerNet (epoch 80) | tiles1280 | 41.42 | 38.26 | 32.64 | 40.47 | 38.91 | 47.04 | 17.34 | 42.13 | 49.27 | 63.49 | 0.617 | 0.387 |
| DINOv2-L/14 + UPerNet (epoch 80) | fuse | 45.84 | 42.40 | 32.48 | 48.54 | 40.97 | 49.98 | 22.47 | 47.02 | 55.32 | 49.01 | 0.614 | 0.641 |

Condition minus whole640 (paired image bootstrap, 95 %)
| Model | Condition | Δ mIoU 19 | Δ mIoU 7 | Δ Crack IoU |
|---|---|---|---|---|
| DINOv2-L/14 + UPerNet (epoch 80) | whole960 | -1.60 [-2.32, -0.92] | -2.32 [-3.84, -0.97] | +0.34 [-1.33, +2.04] |
| DINOv2-L/14 + UPerNet (epoch 80) | whole1280 | -4.02 [-4.99, -2.98] | -5.92 [-7.82, -3.84] | -1.91 [-4.04, +0.18] |
| DINOv2-L/14 + UPerNet (epoch 80) | tiles1280 | -7.39 [-8.64, -6.00] | -6.09 [-7.93, -3.76] | +0.40 [-1.79, +2.94] |
| DINOv2-L/14 + UPerNet (epoch 80) | fuse | -2.97 [-3.83, -2.07] | -1.95 [-3.04, -0.74] | +0.24 [-0.69, +1.33] |

## Files
- `per_condition.csv` (all endpoints), `crack_width.csv` (centre-line recall / precision by width), `size_detection.csv` (regions detected and
  false-positive regions per size bin), `bootstrap_vs_whole640.csv`, `metrics.json`.
