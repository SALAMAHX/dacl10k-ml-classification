# Bridge-defect segmentation on DACL10K

Multi-label semantic segmentation of concrete and steel bridge defects on [dacl10k](https://arxiv.org/abs/2309.00460) (v2), as the perception stage of an automated bridge-inspection system.

## Course context (ECE 9611)

The project has two stages. Stage 1 is restored unchanged in [phase1/](phase1/README.md); stage 2 is the rest of this repository.

| Stage | Commit | Split | What it contains |
|---|---|---|---|
| 1. Image-level classification and 7-class segmentation | `184e2e7` (10 Nov 2026), now in `phase1/` | official train → 85 % train / 15 % validation (seed 42); official validation (975 images) frozen as the **test** set | EDA, majority-class, logistic-regression and random-forest baselines on handcrafted features, ResNet-18 classifiers, a learning-rate sweep; 7-class U-Net, DeepLabV3+, SegFormer-B2/B5 and YOLO11m-seg with tuning runs, a selection rule and **one** locked test evaluation (5 Nov 2026) |
| 2. 19-class benchmark and failure analysis (this page) | `4424c0b` onwards | all 6,935 official train images for training; official validation (975 images) for checkpoint monitoring, threshold studies and all reported numbers | the results below |

In stage 2 the official validation split is used for development, so it no longer serves as an untouched test set for the stage-2 models. Every stage-2 number below is a **validation** number. The only held-out test result of the project is the stage-1 locked evaluation (`phase1/docs/RESULTS_TABLE.md`, `phase1/docs/TEST_PROTOCOL.md`).

## Approach

1. **Train on all 19 classes.**
   - Stage 1 trained the segmentation models on 7 defect classes, with the other 12 classes merged into background.
   - No published dacl10k result uses that setup, so its numbers cannot be compared with the literature. Stage 2 therefore uses all 19 classes and the published protocol.
2. **Benchmark against published results.**
   - Four architectures are trained on all 19 classes under the published protocol.
   - Our DINOv2-L/14 + UPerNet reproduces the best published result: 49.01 % against 49.16 % mIoU.
3. **Focus on the 7 structural defects:** Crack, ACrack, Efflorescence, Rust, Cavity, Spalling and ExposedRebars.
   - They are read from the same 19-class model. There is no separate 7-class training.
   - They are the hardest part of the dataset: mIoU 7 is below mIoU 19 for every model.
   - The failure analysis below explains why: small regions and thin cracks.
4. **End-to-end inspection system** on those 7 defects (next stage; see the end of this page).

All stage-2 numbers are on the official **validation** split (975 images). The official test labels are not public, so no stage-2 result is a test result.

## Stage 1 (course phases): baselines, tuning, selection and the held-out test

Restored unchanged in [phase1/](phase1/README.md) from commit `184e2e7`. Split: official train → 5,893 train / 1,041 validation (15 %, stratified on crack presence, seed 42); official validation (975 images) frozen as the test set. All models were tuned and selected on the 1,041-image validation set.

**Image-level baselines: does the photo contain a Crack?** (`phase1/results/metrics/binary_comparison.csv`; threshold 0.5)

| Model | Val F1 | Test F1 | Test ROC-AUC | Trained weights | Train time |
|---|---|---|---|---|---|
| Majority class | 0.000 | 0.000 | – | 0 | 0 s |
| Logistic regression (HOG + edge features) | 0.390 | 0.405 | 0.596 | – | 0.2 s |
| Random forest (same features) | 0.233 | 0.225 | 0.633 | – | 6.7 s |
| ResNet-18, frozen backbone | 0.493 | 0.511 | 0.726 | 513 | 2.6 s |
| **ResNet-18, fine-tuned, 224 px (selected)** | **0.529** | 0.528 | 0.749 | 11.2 M | 153 s |
| ResNet-18, fine-tuned, 384 px + strong augmentation | 0.526 | 0.568 | 0.785 | 11.2 M | 1,662 s |

- **Tuning (validation only):** learning rate for the frozen head ∈ {1e-3, 3e-4, 1e-4} and for fine-tuning ∈ {3e-4, 1e-4, 3e-5} (head ×10), with early stopping on validation F1 (the weights of the best validation-F1 epoch are kept). The rule "highest validation F1" was fixed in advance (`phase1/classification/README.md`; all runs in `phase1/results/metrics/binary_runs.csv`).
- **Selection:** the 224-px fine-tuned model has the highest validation F1. The 384-px run is better on test, but choosing it for that reason would be test-set selection, so it was not chosen.

**7-class segmentation** (`phase1/docs/`, `phase1/results/experiment_registry.csv`): U-Net, DeepLabV3+, SegFormer-B2/B4/B5 and YOLO11m-seg.
- 41 runs: 4 baselines, 33 tuning runs (optimizer, learning rate, decoder learning rate, schedule, batch size 4–32, resolution 512/768, loss), and 4 seed repeats.
- **Selection rule** (`phase1/docs/FINAL_SELECTION.md`): a tuned recipe replaces the baseline only if it beats it by more than the 3-seed standard deviation (0.0124 mIoU). This rule was written after the validation scores were known but before any test evaluation, as the document states.
- **Held-out test:** run once, on 5 Nov 2026 (`phase1/docs/TEST_PROTOCOL.md`, `phase1/docs/RESULTS_TABLE.md`). The best validation model, SegFormer-B5, reached **test mIoU 0.414** (Dice 0.573) at original image size, against validation 0.445. The other four architectures were tested in the same single run.

## Results: 19-class benchmark (stage 2, validation)

**Architecture benchmark.** All 19 classes, threshold 0.5. mIoU 7 = the 7 defect classes, read from the same 19-class output.

| Model | mIoU 19, best epoch | mIoU 19, epoch 80 | mIoU 7, epoch 80 | Mean precision / recall 19, epoch 80 | Params | GFLOPs (640²) | Latency, batch 1 |
|---|---|---|---|---|---|---|---|
| U-Net (ResNet-50) | 35.72 | 35.68 | 34.09 | 60.0 / 44.5 | 32.5 M | 68 | 15.5 ms |
| DeepLabV3+ (ResNet-50) | 37.70 | 37.36 | 35.40 | 61.2 / 46.8 | 26.7 M | 57 | 14.9 ms |
| SegFormer-B2 | 42.31 | 42.11 | 38.80 | 65.5 / 51.5 | 27.4 M | 98 | 33.9 ms |
| **DINOv2-L/14 + UPerNet** | **49.01** | **48.82** | **44.35** | 71.7 / 57.2 | 351.3 M | 1,370 | 54.3 ms |

- **Reproduction:** our DINOv2-L/14 + UPerNet reaches 49.01 % against the published 49.16 % ([Khan & Kromanis 2026](https://doi.org/10.58286/33926)), with the published recipe. Per class the match is less close: the published per-class results are only a chart, but their text gives 16.20 % IoU for WConccor against our 3.6 % (`results/reproduction/per_class.csv`). Their 51.08 % is a three-model ensemble; we train single models only. Our SegFormer-B2 reaches 42.31 % against the published 42.17 %; it is a comparison, not a reproduction, because its learning rate and augmentation differ from the published recipe.
- **Model differences:** every model is below DINOv2 at epoch 80 in a paired bootstrap. SegFormer-B2 is −6.71 points (95 % CI [−8.22, −5.19]).
- **Best epoch vs epoch 80:** the best epoch is selected on this same validation split, so best-epoch scores are optimistic. Epoch 80 was fixed in advance and is the main number.
- **Not a controlled comparison:** the models share the data, loss, input size, epochs and seed, but differ in learning rate, batch size, pretraining and augmentation (see Known issue). One seed per model. No hyperparameter search was run for the 19-class models; they use the published recipe.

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
- **Small and thin defects fail in every model.** DINOv2 detects 26.2 % of defect regions smaller than 0.05 % of the image (13.5 % for Crack). Crack centre-line recall is 30.3 % at 1 px width against 61.1 % at 8–15 px.
- **Small regions barely move mIoU.** With all other predictions fixed, detecting every small region perfectly would raise mIoU 7 by at most 0.59 points (`results/failure_analysis/small_region_bound.csv`). Precision is above recall, and most missed defect pixels get no class at all. See [results/failure_analysis](results/failure_analysis).

**Negative results** (DINOv2, epoch 80):
- **Flip TTA:** +0.09 points (CI [−0.25, +0.44]).
- **Cross-fitted thresholds:** +0.38 (per class) to +0.50 (global) points.
- **Higher-resolution inference** (scored on the 640 grid) trades mIoU for thin-crack recall:
  - at 960 px: −1.6 points (CI [−2.3, −0.9]); thin-crack recall 42.2 % → 51.2 %;
  - at 1,280 px: −4.0 points;
  - tiled at 1,280 px: −7.4 points; thin-crack recall 63.5 %.
  - Crack IoU shows no significant change at any setting (all CIs include zero).

**Cropping study.** The rule was fixed before any result: compared with a matched baseline, defect-aware cropping had to improve mIoU 19, small-region detection or thin-crack recall without degrading mIoU 19, mIoU 7 or Crack IoU.

| +10 epochs from the epoch-80 DINOv2 | mIoU 19 | mIoU 7 | Crack IoU | Small regions detected | Thin-crack recall |
|---|---|---|---|---|---|
| Matched baseline | 48.51 | 43.58 | 33.79 | 24.88 | 41.36 |
| Defect-aware crops | 48.03 | 42.53 | 33.93 | 23.59 | 44.29 |
| Difference [95 % CI] | −0.49 [−1.66, +0.70] | **−1.05** [−3.01, +0.83] | +0.14 [−2.25, +2.66] | −1.28 [−3.21, +0.53] | **+2.93** (no CI) |

- **Decision: FAIL.** Thin-crack recall improved, but mIoU 7 fell by more than the 0.5-point tolerance. The CI includes zero, so the drop itself is not established.
- As the predefined rule specified, seeds 43 and 44 and the random-crop control were therefore not run.

Full tables are in [results/](results/README.md). The comparison with the published numbers under the same inference conditions is in [results/comparison_with_published.csv](results/comparison_with_published.csv). Figures are in [figures/](figures/). Report figures: Fig. 1 = `fig07`, Fig. 2 = rows 1, 4 and 7 of `fig11`, Fig. 3 = `fig14`.

![Per-class IoU](figures/fig05_per_class_iou.png)
![Small-defect detection](figures/fig07_defect_size_detection_7classes.png)

## Known issue: augmentation of five runs

On 2 Dec 2026 a code change made the training loop apply the full `zoom_flip_color` augmentation even when only `flip` was configured. `zoom_flip_color` is a random zoom-in crop, a flip and a colour jitter. The `flip` output was discarded. This affected five runs:
- SegFormer-B2, U-Net and DeepLabV3+;
- both cropping-study arms.

It did not affect DINOv2-L/14 + UPerNet, which trained earlier.

So those five runs used `zoom_flip_color` + CutMix instead of the flip + CutMix described in the original research notes. The run commits and the code at those commits confirm this.
- **Benchmark:** the comparison is not fully matched in augmentation. The three baselines had stronger augmentation than DINOv2.
- **Cropping study:** the two arms still differ only in the cropping step.

The configs in `configs/` set `aug: zoom_flip_color` for those runs, so this repository reproduces what was actually run. The reported numbers are unchanged.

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
scripts/                  entry points (below), make_figures.py, qualitative.py and smoke_test.py
results/                  reported tables (CSV / JSON / Markdown), training logs, qualitative selection
figures/                  fig01-fig14 (PDF + PNG; fig11 JPEG), all drawn by scripts/make_figures.py and scripts/qualitative.py
phase1/                   stage 1, unchanged from commit 184e2e7: classification baselines, 7-class segmentation, tuning, locked test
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

# 4. figures (fig01-fig10, fig12-fig14 from results/, CPU, ~1 min; fig11 needs the checkpoints and the cache, GPU, ~2 min)
python scripts/make_figures.py
python scripts/qualitative.py

# interrupted training: add --resume; quick check: --n_train 32 --n_val 8 --epochs 1 --max_steps 2 --name test
```

**Run order and runtime.**
1. Set up: install, then `scripts/smoke_test.py` (about 2–3 min on CPU).
2. Data: `prepare_data.py --download` (download time depends on the connection; the cache needs about 23 GB).
3. Training: about 25 h for DINOv2, then 3.4–5.5 h for each other model, plus 2 × 3.3 h for the cropping arms, on one RTX A6000.
4. Evaluation and analysis scripts: about 1–2 h in total on the GPU.
5. Figures.

Only steps 1 and 5 (`make_figures.py`) run without the checkpoints. Stage 1 has its own commands in [phase1/README.md](phase1/README.md).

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

## ECE 9611 requirement map

| Requirement | Where |
|---|---|
| Problem, dataset, licence | this page; [data/README.md](data/README.md) |
| EDA, frozen split, preprocessing fitted on train | `phase1/classification/scripts/01_eda.py`, `phase1/results/metrics/eda_summary.csv`, `splits.csv`; stage 2: `scripts/dataset_stats.py`, fig01, fig02 |
| Baselines and two or more tree models | majority class, logistic regression, random forest (`phase1/classification/scripts/02_classical_ml.py`). **Only one tree model exists.** |
| CNN / deep models | ResNet-18 (phase1); U-Net, DeepLabV3+, SegFormer, YOLO11m-seg (phase1); U-Net, DeepLabV3+, SegFormer-B2, DINOv2-L/14 + UPerNet (stage 2) |
| Parameters, training and inference time, seed | tables above; `phase1/docs/RESULTS_TABLE.md`; `results/benchmark/metrics.json` |
| MLP | Not trained. |
| Cross-validation | Not used: one fixed validation split (only the threshold study uses 2-fold cross-fitting). |
| HPO on validation only | ResNet-18 learning-rate sweep; 33 tuning runs for the 7-class models (`phase1/results/experiment_registry.csv`). No search for the 19-class models. |
| Model selection on validation | `phase1/classification/README.md`, `phase1/docs/FINAL_SELECTION.md` |
| One evaluation on the held-out test set | `phase1/docs/TEST_PROTOCOL.md`, `phase1/docs/RESULTS_TABLE.md` (5 Nov 2026) |
| Uncertainty | 3 seeds for SegFormer-B2/B5 (phase1); paired image bootstrap intervals (stage 2) |
| Failure analysis | `phase1` README section 6; `results/failure_analysis/`, fig07, fig09, fig11 |
| Checkpoints, configuration, preprocessing state | configs in `configs/` and `phase1/configs/`; the checkpoints are not in git (size and licence); SHA-256 hashes of the stage-1 checkpoints are in `phase1/results/experiment_registry.csv` |
| Smoke test | `python scripts/smoke_test.py` |
| Figures from code | `scripts/make_figures.py`, `scripts/qualitative.py` |

Submission: the final commit hash is the one recorded with the course submission (`git log -1`).
