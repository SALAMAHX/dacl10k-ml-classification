> **Stage 1, restored unchanged from commit `184e2e7` (10 Nov 2026).** Apart from this note, every file in `phase1/` is byte-identical to that commit; nothing was re-run or edited. Run the commands below from inside `phase1/` (it is its own project root). The classification checkpoints were trained on a Mac and the 7-class checkpoints on the Alliance cluster; neither is in this repository, so the numbers below are the stored results of those runs. For the stage-2 work (19-class benchmark), see the [main README](../README.md).

# Bridge-defect detection on DACL10K: classification baselines and segmentation benchmark

Master's research and ECE 9611 course project. The data are bridge-inspection photos (DACL10K v2). The project asks two
questions about the same photos, and answers them in two stages:

| | Stage 1: classification (baselines) | Stage 2: segmentation (main benchmark) |
|---|---|---|
| Question | Does the photo contain a defect? | Where exactly is each defect, pixel by pixel? |
| Output | One yes/no per photo (Crack), or 19 yes/no labels | A mask for each of 7 defect classes |
| Models | Majority class, logistic regression, random forest (hand-made features), ResNet-18 (frozen and fine-tuned) | U-Net, DeepLabV3+, SegFormer-B2, SegFormer-B5, YOLO11m-seg |
| Main metrics | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC | IoU, Dice (=F1), precision, recall, per class and averaged |
| Best result | Binary Crack F1 0.528 (selected on validation) | SegFormer-B5, test mIoU 0.414, Dice 0.573 |
| Code | `classification/` | `src/`, `scripts/`, `configs/` |
| Results | Section 3 below and `classification/README.md` | Section 6 below |

**What the project accomplishes.**
1. It sets simple baselines (stage 1) so any deep model has something to beat.
2. It compares five segmentation architectures under one fixed protocol: same split, same seed, same scorer, one
   frozen test evaluation.
3. It reports where models fail (Cavity and Crack are weak for every model), what each model costs (parameters,
   latency), and which is the best candidate for a robot (UGV).

Model size was the only reliable gain over 41 tuning experiments; nothing else beat seed noise.

## 1. Objective

Establish a defensible benchmark of **accuracy, generalisation and cost** for U-Net, DeepLabV3+, SegFormer-B2,
SegFormer-B5 and YOLO11m-seg on the same data, the same splits (seed 42), the same metric and one frozen test protocol,
and identify which model is the best candidate for deployment.

## 2. Dataset and classes

DACL10K v2 (Flotzinger et al., WACV 2024; **CC BY-NC 4.0**), read in place and never modified.
Seven target classes: **Crack, ACrack, Efflorescence, Rust, Cavity, Spalling, ExposedRebars** (`Crack` is exactly `Crack`;
`ACrack` is a separate class).

| subset | photos | origin |
|---|---|---|
| train | 5,893 | 85 % of the official `train` split |
| val | 1,041 | random 15 % of the official `train` split (stratified on crack presence, seed 42) |
| test | 975 | the official `validation` split (labelled; the official test set is on a closed server, so scores are not comparable with the leaderboard) |
| unlabeled | 1,011 | official `testdev`, never scored |

What the audit established (`docs/DATASET_AUDIT.md`): all annotation files exist, including for the 975 test photos; no
exact duplicates across splits; **classes overlap on the same pixel** (95 % of ExposedRebars pixels are also Rust, 80 % also
Spalling), so every model predicts one independent yes/no map per class; there is no background class, and pixels of the
other 12 DACL10K classes (Weathering, Wetspot, Graffiti, ...) count as background (26 % of background pixels carry such a
label); the validation set is a slice of the training pool, so photos of the same structure can sit on both sides.

## 3. Segmentation versus classification

The two stages answer different questions, so their scores are **not comparable** (a photo-level F1 says whether a defect
is present; a pixel-level IoU says where it is).

* **Classification (stage 1, baselines)**: `classification/`, scripts `01` to `05`, one JSON per run. Photo-level, so it
  only says whether a defect is present.
* **Segmentation (stage 2, main benchmark)**: `src/`, `scripts/`, `configs/`. Everything from section 4 on.

### Stage 1 results: binary `Crack` presence (threshold 0.5; test = 975 photos, 26 % positive)

| model | val F1 | test accuracy | test precision | test recall | test F1 |
|---|---|---|---|---|---|
| majority class ("never crack") | 0.000 | 0.739 | 0.000 | 0.000 | 0.000 |
| logistic regression (HOG + edge features) | 0.390 | 0.582 | 0.322 | 0.547 | 0.405 |
| random forest (same features) | 0.233 | 0.724 | 0.419 | 0.154 | 0.225 |
| ResNet-18, frozen backbone | 0.493 | 0.651 | 0.403 | 0.701 | 0.511 |
| **ResNet-18, fine-tuned, 224 px (selected)** | **0.529** | 0.683 | 0.431 | 0.681 | **0.528** |
| ResNet-18, fine-tuned, 384 px + strong augmentation | 0.526 | 0.754 | 0.523 | 0.622 | 0.568 |

The selected model is the one with the highest **validation** F1, a rule fixed in advance. The 384 px run scores higher on
test, but choosing it for that reason would be test-set selection, so it is reported as a lead to confirm with more seeds.
Accuracy is shown but misleading here: always answering "no crack" already scores 0.739.

The 19-label version (fine-tuned ResNet-18) reaches micro-F1 0.601 and macro-F1 0.538 on test. Full tables, learning-rate
comparison, training times and per-class results: `classification/README.md` and `results/metrics/binary_comparison.csv`,
`multilabel_test_summary.csv`, `multilabel_test_per_class.csv`. Figures: `results/figures/eda_*`, `classical_*`,
`resnet_*`, `multilabel_*`.

These numbers were produced on a Mac and have not been re-run on the cluster; they match the metric CSVs stored in
`results/metrics/`. Both stages score the same 975 test photos, disclosed in `docs/TEST_PROTOCOL.md`.

## 4. Architectures compared and why

| model | idea | why it is in the study |
|---|---|---|
| **U-Net** (ResNet-50, ImageNet) | encoder-decoder with skip connections that copy high-resolution features to the decoder | the standard baseline for pixel masks |
| **DeepLabV3+** (ResNet-50, ImageNet) | atrous (dilated) convolutions and a spatial pyramid to see several scales at once, plus a light decoder | multi-scale context for objects of very different size (thin cracks versus large spalls) |
| **SegFormer-B2** (MiT-B2, ImageNet) | hierarchical transformer encoder (global attention) and a small all-MLP decoder | tests whether transformers help; B2 is a small, fast size |
| **SegFormer-B5** (MiT-B5, ImageNet) | same design, about 3.3 times larger | isolates the effect of model size |
| **YOLO11m-seg** (COCO) | single-stage real-time detector that predicts boxes plus mask prototypes (instances) | a real-time model suited to a robot; instance output is converted to per-class masks for a fair comparison |

U-Net, DeepLabV3+ and SegFormer use `segmentation-models-pytorch` 0.6.0 with a Dice loss; YOLO uses its own Ultralytics recipe
(mosaic augmentation, mixed precision; AGPL-3.0). The comparison is therefore architecture plus recipe.

## 5. Method

* One split, seed 42, 512 x 512 network input (the photo is squashed; the aspect ratio is not kept), ImageNet normalisation.
* One scorer for every model (`src/evaluation/metrics.py`): counts are summed over the whole split, then IoU and Dice are
  computed per class and averaged over the seven classes; probability threshold 0.5 (YOLO: confidence 0.25); a class absent
  from truth and prediction is left out of the mean; false alarms on an absent class score 0.
* Scores are reported **at the original photo size** (probabilities upsampled to the photo, ground truth drawn at that size);
  the older 512 x 512 protocol is kept alongside for continuity. The new scorer reproduces all 12 earlier validation
  scores to within 4.3e-06 (`docs/METRIC_AUDIT.md`).
* Settings were chosen on validation only. One final checkpoint per architecture was fixed by a written rule **before** the
  test split was opened (`docs/FINAL_SELECTION.md`); the test split is evaluated once (`docs/TEST_PROTOCOL.md`).

## 6. Verified results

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

Full tables (per class, seeds) in `docs/RESULTS_TABLE.md`; sources in `results/experiment_registry.csv` and
`results/metrics/canonical/`. Figures in `results/figures/`: `model_comparison`, `per_class_iou`, `accuracy_vs_latency`,
`confusion_b5`, `learning_curves`, `val_miou_vs_epoch`, `qualitative_comparison`, `dataset_gt_examples` (PNG and PDF), plus
the figures listed under "Additional analysis" below. The photos in the figures come from DACL10K (CC BY-NC 4.0, see section 10).

On the held-out test split (run once, locked protocol) the ranking matches validation: **SegFormer-B5 0.414 mIoU / 0.573 Dice**,
SegFormer-B2 0.369, DeepLabV3+ 0.336, U-Net 0.325, YOLO11m-seg 0.272; every model scores lower on test than on validation.

### What the 41 experiments say (`docs/EXPERIMENT_SUMMARY.md`, `docs/TRAINING_AUDIT.md`)

* **Model size mattered; tuning did not.** SegFormer-B5 beat SegFormer-B2 in every run (three seeds each, +0.019 mIoU at both
  protocols). Learning rates, loss, batch size, scheduler, resolution (768 px) and 50 epochs gave differences inside seed noise
  for every architecture; the best tuned runs of U-Net, DeepLabV3+ and YOLO were only +0.003 to +0.004 above their baselines.
* **SegFormer-B2's first 0.406 was a lucky seed**; the three-seed mean is 0.393 +/- 0.012 (512 px protocol).
* **Overfitting**: YOLO overfits clearly (validation loss rises while training loss falls). The semantic models show a large
  train-validation loss gap but flat, not degrading, validation scores.
* **Weak classes** for every model: Cavity (IoU 0.06-0.11 on validation, 0.08-0.20 on test) and Crack (0.26-0.31 on validation,
  0.28-0.33 on test). On validation, the B5 confusion matrix shows 74 % of Cavity pixels predicted as background.

### Additional analysis (added 2026-11-09)

Per-class charts and error analysis built only from the saved results above or from the existing checkpoints; nothing was
retrained and the test split was not run again. Test figures are drawn from `results/metrics/canonical/test/`; everything that
needed new inference was run on the **validation** split at 512 x 512 (each re-scored model matches its stored validation mIoU
to within 0.0005).

| figure | script | split |
|---|---|---|
| `per_class_iou_comparison`, `per_class_iou_b2_vs_b5` (PNG 300 DPI and PDF) | `scripts/make_per_class_iou_figure.py` | test |
| `report_model_comparison_test`, `report_confusion_test`, `report_class_imbalance`; table `results/report/model_comparison_test.csv` | `scripts/make_report_figures.py` | test; class counts from the dataset audit |
| `val_pr_curves`, `val_failure_summary`, `val_predictions`, `val_prob_heatmaps_*`; tables `results/report/val_*.csv` | `scripts/run_validation_inference.py`, then `scripts/analyze_validation_errors.py` | validation |

* **Failure analysis (SegFormer-B5, validation).** Cavity is the weakest class (IoU 0.14, precision 0.31, recall 0.20; under 10 %
  of it is found in 66 % of the photos that contain it); Crack follows (43 % of photos with a crack have under 10 % of it found).
  Between 23 % and 37 % of its false-alarm pixels fall in photos that contain none of that class, and edge misplacement explains
  only 12-23 % of the errors for most classes (Crack 59 %, but cracks are only a few pixels wide, so the 3 px edge band covers
  nearly the whole crack).
* **YOLO11m-seg has no pixel probabilities.** Its curves and heatmaps use the highest instance confidence per pixel and class, so
  its average precision is not comparable with the semantic models'. Average precision and IoU also rank some models differently,
  so average precision is not used as evidence that one model beats another.
* The example photos in `val_predictions` are chosen by a fixed rule from SegFormer-B5's per-photo errors (`results/report/val_examples.csv`).

## 7. Limitations

* Single run per configuration except SegFormer-B2 and B5 (three seeds); no confidence intervals or significance tests.
* Validation scores of selected checkpoints are optimistic (best epoch picked on the same split).
* Validation is drawn from the training pool; test is a different pool with a different class mix.
* 512 px squashed input: thin cracks lose detail; the 512 px masks are 93-99.7 % IoU-consistent with full-resolution masks.
* Other-12-classes-as-background penalises detections of unlabelled-for-this-task damage.
* The test split was also scored by the earlier classification stage (different models, different task).
* All latencies are A100 numbers; no CPU or UGV hardware has been measured, and **no UGV imagery has been evaluated**.
* Classification-stage numbers are carried over, not re-verified.

## 8. Reproduce

The dataset is not in the repository: `data/README.md` has the download link and checksum, and `configs/dataset/local.json`
(git-ignored; copy `local.example.json`) points to it. In the commands below `<project-dir>`, `<allocation>` and `<user>` are
your cluster project folder, Slurm allocation and login. Add `--mail-user=<email> --mail-type=END,FAIL` to any `sbatch` call
to be notified.

```bash
# once per login session (cluster)
cd <project-dir>
source cluster/env.sh && source ~/envs/dacl10k/bin/activate
cp configs/dataset/local.example.json configs/dataset/local.json     # set data_root (or export DACL10K_ROOT)

python scripts/audit_dataset.py            # dataset validation  (sbatch --account=<allocation>_cpu ... cluster/audit_cpu.sh)
python -m src.data.segmentation 512        # cache 512 px photos and masks, once
python -m pytest tests -q && python scripts/smoke_test.py            # automated checks

# training: one job per config (A100)
sbatch --account=<allocation>_gpu --partition=gpubase_bygpu_b2 --gres=gpu:a100:1 --time=0-11:00 \
       --job-name=b5 cluster/train_config.sh configs/experiments/seg7_tune_b5_adamw6e-5_dec10.json
sbatch ... cluster/train_yolo_config.sh configs/experiments/yolo7_yolo11m.json

python scripts/build_registry.py           # registry of every run, from the saved files

# validation evaluation (canonical scorer, both protocols)
sbatch --account=<allocation>_gpu --partition=gpubase_bygpu_b2 --gres=gpu:a100:1 --time=0-03:00 \
       cluster/evaluate.sh --split val --models seg7_segformer_b2 seg7_tune_b5_adamw6e-5_dec10

# final TEST evaluation: once, only after the gate passes (docs/TEST_PROTOCOL.md)
python scripts/check_test_preconditions.py
sbatch ... cluster/evaluate.sh --split test --confirm-test --models <the five ids in docs/TEST_PROTOCOL.md>

# figures and tables
python scripts/audit_training.py && python scripts/make_figures.py && python scripts/make_results_table.py
sbatch ... cluster/gpu_script.sh scripts/make_qualitative.py         # same photos for every model
sbatch ... cluster/gpu_script.sh scripts/benchmark_inference.py     # latency, FLOPs, memory on an idle GPU

# segment a new photo (or a folder): per-class masks + overlay + timing breakdown
python -m src.inference.cli --checkpoint results/checkpoints/seg7_tune_b5_adamw6e-5_dec10.pt \
       --image frame.jpg --out results/predictions/frame
```

Environment: Python 3.12.4, PyTorch 2.14.1 (CUDA 13.2), segmentation-models-pytorch 0.6.0, Ultralytics 8.4.202; exact versions
in `requirements-lock.txt`, a full `pip freeze` and the module list in `results/archive/environment_2026-11-05.txt`. Checkpoint
SHA-256 hashes: `results/archive/manifest_2026-11-05/sha256_checkpoints.txt`. Layout and the old-to-new path map:
`docs/REPOSITORY_LAYOUT.md`. Cluster notes: `cluster/README.md`.

## 9. Next research steps and UGV roadmap

* **Most valuable next experiment**: train on **native-resolution crops** and predict with a sliding window, targeting Crack
  (IoU 0.26-0.31 for every model, the thesis's main class). The 512 px squash discards thin-crack detail, and the 768 px
  whole-image runs did not help, so the test is crops, not just larger images. Run it with SegFormer-B2 first (cheap), three seeds.
* Review Cavity labels (it has the most polygons of any class and the lowest IoU) to separate label noise from model weakness.
* Add per-class thresholds chosen on validation and flip-averaging if a small gain is wanted (post-hoc gains of +0.001 to
  +0.009 mIoU exist for B2, B4 and B5; not part of the locked protocol).
* **UGV**: (1) label a few hundred UGV frames and measure the domain gap before anything else; (2) benchmark on the UGV
  computer (an earlier, contended post-hoc run gave SegFormer-B2 933 ms in FP32 and 371 ms with int8 on 8 CPU threads, mIoU
  0.4055 to 0.3974: indicative only); (3) ONNX export and lower resolution; (4) camera-LiDAR projection and multi-view fusion
  as outlined in `docs/THESIS_EXTENSION.md`. Make no novelty claim before comparing against existing research.

## 10. Licences and citations

Dataset: DACL10K, CC BY-NC 4.0 (non-commercial). Ultralytics YOLO: AGPL-3.0. segmentation-models-pytorch: MIT. Please cite
Flotzinger et al., "dacl10k: Benchmark for Semantic Bridge Damage Segmentation", WACV 2024, and the SegFormer, DeepLabV3+,
U-Net and YOLO papers when using the corresponding models.
