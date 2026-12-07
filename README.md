# Bridge-defect segmentation on DACL10K

Master's research by Meshal Salamah: multi-label semantic segmentation of concrete and steel bridge defects on [dacl10k](https://arxiv.org/abs/2309.00460) (v2), as the perception stage of an automated bridge-inspection system.

## Approach

1. **Train on all 19 classes.**
   - The previous version of this repository trained on 7 defect classes only, with the other 12 classes merged into background.
   - No published dacl10k result uses that setup, so its numbers could not be compared with the literature. It also reported the official validation split as "test".
   - That version is superseded. It remains in the git history.
2. **Benchmark against published results.**
   - Four architectures are trained on all 19 classes under the published protocol.
   - Our DINOv2-L/14 + UPerNet reproduces the best published result: 49.01 % against 49.16 % mIoU.
3. **Focus on the 7 structural defects:** Crack, ACrack, Efflorescence, Rust, Cavity, Spalling and ExposedRebars.
   - They are read from the same 19-class model. There is no separate 7-class training.
   - They are the hardest part of the dataset: mIoU 7 is below mIoU 19 for every model.
   - The failure analysis below explains why: small regions and thin cracks.
4. **End-to-end inspection system** on those 7 defects (next stage; see the end of this page).

All numbers are on the official **validation** split (975 images). The test labels are not public, so no result here is a test result.

## Results: 19-class benchmark

**Architecture benchmark.** All 19 classes, threshold 0.5. mIoU 7 = the 7 defect classes, read from the same 19-class output.

| Model | mIoU 19, best epoch | mIoU 19, epoch 80 | mIoU 7, epoch 80 | Mean precision / recall 19, epoch 80 | Params | GFLOPs (640²) | Latency, batch 1 |
|---|---|---|---|---|---|---|---|
| U-Net (ResNet-50) | 35.72 | 35.68 | 34.09 | 60.0 / 44.5 | 32.5 M | 68 | 15.5 ms |
| DeepLabV3+ (ResNet-50) | 37.70 | 37.36 | 35.40 | 61.2 / 46.8 | 26.7 M | 57 | 14.9 ms |
| SegFormer-B2 | 42.31 | 42.11 | 38.80 | 65.5 / 51.5 | 27.4 M | 98 | 33.9 ms |
| **DINOv2-L/14 + UPerNet** | **49.01** | **48.82** | **44.35** | 71.7 / 57.2 | 351.3 M | 1,370 | 54.3 ms |

- **Reproductions:** our DINOv2-L/14 + UPerNet reaches 49.01 % against the published 49.16 % ([Khan & Kromanis 2026](https://doi.org/10.58286/33926)). Our SegFormer-B2 reaches 42.31 % against the published 42.17 %.
- **Model differences:** every model is below DINOv2 at epoch 80 in a paired bootstrap. SegFormer-B2 is −6.71 points (95 % CI [−8.22, −5.19]). The best epoch is selected on the validation split, so epoch 80 is reported alongside it.
## Results: the 7 defect classes

IoU in %, epoch 80, threshold 0.5, from the 19-class models above:

| Defect | U-Net R50 | DeepLabV3+ R50 | SegFormer-B2 | DINOv2-L/14 + UPerNet |
|---|---|---|---|---|
| Crack | 28.0 | 27.7 | 29.7 | **32.2** |
| ACrack | 43.4 | 47.6 | 54.2 | **56.8** |
| Efflorescence | 33.0 | 34.0 | 38.4 | **43.4** |
| Rust | 39.6 | 39.2 | 44.6 | **50.8** |
| Cavity | 15.4 | 19.9 | 18.3 | **24.1** |
| Spalling | 39.5 | 40.0 | 43.4 | **47.3** |
| ExposedRebars | 39.9 | 39.3 | 43.0 | **55.9** |
| **mIoU 7** | 34.09 | 35.40 | 38.80 | **44.35** |

- **DINOv2-L/14 + UPerNet is best on every defect class.** With flip TTA and a cross-fitted global threshold it reaches 45.20 % mIoU 7 (and 49.94 % mIoU 19).
- **Crack and Cavity are the weakest classes.** Both consist mostly of small or thin regions.
- **Small and thin defects fail in every model.** At most 13.5 % of crack regions smaller than 0.05 % of the image are detected. Crack centre-line recall is 30 % at 1 px width against 61 % at 8–15 px. Precision is above recall, and most missed defect pixels get no class at all. See [results/failure_analysis](results/failure_analysis).

**Negative results** (DINOv2, epoch 80):
- **Flip TTA:** +0.09 points (CI [−0.25, +0.44]).
- **Cross-fitted per-class thresholds:** +0.4 to +0.5 points.
- **Higher-resolution inference** (scored on the 640 grid):
  - at 960 px: −1.6 points (CI [−2.3, −0.9]);
  - at 1,280 px: −4.0 points;
  - tiled at 1,280 px: −7.4 points.
  - Crack IoU stays flat throughout, so resolution is not what limits thin cracks.

**Cropping study.** The rule was fixed before any result: compared with a matched baseline, defect-aware cropping had to improve mIoU 19, small-region detection or thin-crack recall without degrading mIoU 19, mIoU 7 or Crack IoU.

| +10 epochs from the epoch-80 DINOv2 | mIoU 19 | mIoU 7 | Crack IoU | Small regions detected | Thin-crack recall |
|---|---|---|---|---|---|
| Matched baseline | 48.51 | 43.58 | 33.79 | 24.88 | 41.36 |
| Defect-aware crops | 48.03 | 42.53 | 33.93 | 23.59 | 44.29 |
| Difference [95 % CI] | −0.49 [−1.66, +0.70] | **−1.05** [−3.01, +0.83] | +0.14 [−2.25, +2.66] | −1.28 [−3.21, +0.53] | **+2.93** |

- **Decision: FAIL.** Thin-crack recall improved, but mIoU 7 fell by more than the 0.5-point tolerance.
- As pre-registered, seeds 43 and 44 and the random-crop control were therefore not run.

Full tables are in [results/](results/README.md). The comparison with the published numbers under the same inference conditions is in [results/comparison_with_published.csv](results/comparison_with_published.csv). Figures are in [figures/](figures/).

![Per-class IoU](figures/per_class_iou.png)
![Small-defect detection](figures/size_detection_7defects.png)

## Known issue: augmentation of five runs

On 2 Dec 2026 a code change made the training loop apply the full `zoom_flip_color` augmentation even when only `flip` was configured. `zoom_flip_color` is a random zoom-in crop, a flip and a colour jitter. The `flip` output was discarded. This affected five runs:
- SegFormer-B2, U-Net and DeepLabV3+;
- both cropping-study arms.

It did not affect DINOv2-L/14 + UPerNet, which trained earlier.

So those five runs used `zoom_flip_color` + CutMix instead of the flip + CutMix described in the original research notes. The run commits and the code at those commits confirm this.
- **Benchmark:** the comparison is not fully matched in augmentation. The three baselines had stronger augmentation than DINOv2.
- **Cropping study:** the two arms still differ only in the cropping step.

The configs in `configs/` set `aug: zoom_flip_color` for those runs, so this repository reproduces what was actually run. The reported numbers are unchanged. Any paper text describing the recipe must be corrected accordingly.

## Next stage: end-to-end inspection system

This stage is not implemented in this repository yet, and no result on it is claimed. The plan:

1. **Onboard model.** Choose between DINOv2-L/14 + UPerNet (accuracy) and SegFormer-B2 (27 M parameters, about 14× fewer GFLOPs), depending on the robot's compute.
   - Export to ONNX/TensorRT.
   - Output the 7 defect channels.
   - Apply per-class temperature calibration.
2. **ROS node.** Takes RGB-D frames from the inspection robot (RealSense on a Husky UGV) and publishes defect masks and probabilities.
3. **3-D localisation.** Back-project the masks with depth into the LiDAR map and fuse them over frames.
   - This needs a camera–LiDAR extrinsic calibration.
4. **Measurement.** Crack length from the centre line plus depth, and spalling area.
5. **Field validation.** Labelled robot frames and tape-measured defects, reporting detection rate, false alarms per metre and length error.

## Method

| Component | Setting |
|---|---|
| Data | dacl10k v2: 6,935 official train images → 975 official validation images; squashed to 640 × 640 (INTER_AREA); 19 independent sigmoids (multi-label) |
| Loss | BCE + soft Dice (batch-level, ε = 1, weight 1), masked by a valid-pixel map |
| Optimiser | AdamW (0.9, 0.999); weight decay 0.01 on weights only; decoder LR = 10 × encoder LR; gradient clipping 1.0; bf16 |
| Schedule | 80 epochs, effective batch 32, linear warm-up over 1,500 steps from 10 % of the LR, then cosine decay to 0 |
| Encoder LR | DINOv2 2e-5; SegFormer-B2 6e-5; U-Net and DeepLabV3+ 1e-4 |
| Augmentation | CutMix p 0.5, plus `flip` (DINOv2) or `zoom_flip_color` (other runs; see Known issue) |
| Metrics | dataset-level IoU / precision / recall / F1 at 0.5; paired image bootstrap (1,000 resamples) |
| Region detection | coverage ≥ 50 % and purity ≥ 50 %, with 2-px tolerance |
| Crack width | 2 × distance transform − 1 on the skeleton |

Defect-aware cropping (`--crops defect`):
- Each sample is replaced with p 0.5 by a crop of its original full-resolution image.
- Zoom z ~ log-U(1, 3).
- With p 0.5 the window is centred on a small defect or a crack polygon; otherwise it is placed uniformly at random.
- Labels are re-rasterised from the polygons.
- `--crops random` is the control: the same random draws, but always a uniform position.

## Repository layout

```
configs/benchmark/        4 training configs (DINOv2-L/14 + UPerNet, SegFormer-B2, U-Net, DeepLabV3+)
configs/cropping_study/   matched baseline, defect-aware crops, random-crop control (not run)
configs/checkpoints.yaml  the evaluated checkpoints (paths relative to $DACL_RUNS)
data/                     how to obtain the dataset (nothing else is committed)
src/                      data.py, models.py, losses.py, metrics.py, evaluation.py, paths.py
scripts/                  entry points (below) and smoke_test.py
results/                  reported tables (CSV / JSON / Markdown) and training logs
figures/                  final figures (PDF; PNG previews)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.11
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python scripts/smoke_test.py                               # about 2 min on CPU, synthetic data
```

Experiments used one NVIDIA RTX A6000 (48 GB). DINOv2-L/14 + UPerNet takes about 25 h for 80 epochs. The other models take 3.4–5.5 h.

## Data

```bash
python scripts/prepare_data.py --download    # downloads dacl10k v2 to data/raw and builds the 640 x 640 cache in data/sq640_19 (~23 GB)
python scripts/dataset_stats.py              # class distribution and region sizes -> results/dataset
```

Details and licence: [data/README.md](data/README.md). The locations can be changed with the `DACL_RAW`, `DACL_CACHE` and `DACL_RUNS` environment variables.

## Reproducing the experiments

```bash
# 1. architecture benchmark (one seed, 42); runs are written to runs/<name>_s42/
python scripts/train.py --config configs/benchmark/dinov2_l_upernet.yaml
python scripts/train.py --config configs/benchmark/segformer_b2.yaml
python scripts/train.py --config configs/benchmark/unet_r50.yaml
python scripts/train.py --config configs/benchmark/deeplabv3plus_r50.yaml
python scripts/evaluate.py --cost                           # -> results/benchmark (accuracy, P/R/F1, bootstrap, cost)

# 2. failure analysis and the inference-only negative results
python scripts/failure_analysis.py                          # -> results/failure_analysis
python scripts/inference_tta_thresholds.py                  # -> results/tta_thresholds
python scripts/inference_resolution.py                      # -> results/inference_resolution (needs data/raw)

# 3. cropping study (continues runs/dinov2_l_upernet_s42/ckpt/latest.pt for 10 epochs)
python scripts/train.py --config configs/cropping_study/baseline.yaml
python scripts/train.py --config configs/cropping_study/defect_crops.yaml
python scripts/cropping_study.py                            # -> results/cropping_study (+ decision.json)
python scripts/inference_tta_thresholds.py --keys crop_baseline,crop_defect --out results/cropping_study/tta_thresholds

# interrupted training: add --resume; quick check: --n_train 32 --n_val 8 --epochs 1 --max_steps 2 --name test
```

Segment new images:

```bash
python scripts/predict.py --checkpoint runs/dinov2_l_upernet_s42/ckpt/latest.pt --model dinov2_l_upernet --input my_images/ --output predictions/ [--tta]
```

This writes `<image>.npz`, holding boolean masks of shape (19, H, W), and `<image>_overlay.jpg` with the 7 defect classes drawn in.

Training on GPUs is not bit-deterministic (cuDNN autotuning), so a retrained model differs slightly from ours. The trained checkpoints are not included in this repository.

## Verification

- `scripts/smoke_test.py` passes on CPU: synthetic data, then data preparation, statistics, training (including resume and defect-aware crops), evaluation, failure analysis, TTA/thresholds and prediction. It also validates every config key.
- **Equivalence with the original research code.** Both code bases were run on the same inputs: 8 training images, 48 validation images, and the trained DINOv2 and SegFormer checkpoints. All 37 compared outputs are bit-identical:
  - augmentations, CutMix, both crop modes and the loss;
  - parameter names and shapes of all four models;
  - pixel counts, probability histograms, region detection, crack width, clDice, flip TTA, cross-fitted thresholds and bootstrap intervals.
- **Full validation split (975 images), release scripts, original checkpoints.** `evaluate.py` and `cropping_study.py` reproduce the reported results exactly. This covers mIoU 19 and mIoU 7 for all 8 checkpoints:
  - DINOv2: 49.01 / 48.82
  - SegFormer-B2: 42.31 / 42.11
  - U-Net: 35.72 / 35.68
  - DeepLabV3+: 37.70 / 37.36

  (best epoch / epoch 80). It also covers the cropping study: crops 48.03 against baseline 48.51, all bootstrap intervals identical, decision **FAIL**.

## Weights and licences

Pretrained weights are downloaded by the libraries on first use. None is stored here.

| Weights | Source | Licence |
|---|---|---|
| DINOv2-L/14 | `facebook/dinov2-large` (Hugging Face) | Apache-2.0 |
| MiT-B2 (SegFormer) | `nvidia/mit-b2` (Hugging Face) | NVIDIA Source Code License (non-commercial research) |
| ResNet-50 (U-Net, DeepLabV3+) | ImageNet weights via segmentation_models_pytorch | BSD-3-Clause (torchvision) |

- **Dataset:** CC BY-NC 4.0.
- **Our checkpoints:** they derive from the data and these weights, so if shared at all they may only be distributed for non-commercial use (for example as a GitHub Release asset, not in git).
- **Third-party code:** none is copied into this repository. Models come from `transformers`, `segmentation_models_pytorch` and `timm` as dependencies (Apache-2.0 / MIT).

## References

- J. Flotzinger, P. J. Rösch, T. Braml. dacl10k: Benchmark for Semantic Bridge Damage Segmentation. WACV 2024.
- R. U. Khan, R. Kromanis. Automated Visual Inspection of Bridge Defect Segmentation Using Large-Scale Pretrained Models. EWSHM 2026, doi:10.58286/33926.
- M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR 2024.
- T. Xiao et al. Unified Perceptual Parsing for Scene Understanding (UPerNet). ECCV 2018.
- E. Xie et al. SegFormer. NeurIPS 2021.
- S. Yun et al. CutMix. ICCV 2019.
- S. Shit et al. clDice. CVPR 2021.
