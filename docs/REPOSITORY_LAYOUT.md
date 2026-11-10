# Repository layout and where things moved (2026-11-05 restructure)

Code was moved into packages; the table at the end maps each old path to its new place. Five configs that never
produced a result were removed.

```text
README.md  requirements.txt  requirements-lock.txt
configs/
  dataset/        local.example.json (copy to local.json and set data_root; local.json is git-ignored)
  experiments/    one JSON per segmentation run (seg7_*, yolo7_*) and final_models.json
src/
  data/           dataset.py (labels, splits, table), segmentation.py (polygons -> masks, cache, SegDataset)
  models/         segmentation.py (U-Net / DeepLabV3+ / SegFormer builders), utils.py
  training/       segmentation.py (training loop), yolo.py (YOLO data prep and training), utils.py (seed, device)
  evaluation/     metrics.py (canonical scorer), instances.py (YOLO instances -> masks), semantic.py (quick 512 px score),
                  yolo.py, posthoc.py (TTA, thresholds, quantisation)
  inference/      segmenter.py (any model: RGB photo -> per-class masks, timed), cli.py
  visualization/  overlay.py
scripts/          run_benchmark.py, evaluate_models.py, build_registry.py, audit_dataset.py, audit_training.py,
                  summarize_*.py, make_figures.py, make_qualitative.py, make_results_table.py, benchmark_inference.py,
                  check_test_preconditions.py, smoke_test.py, make_per_class_iou_figure.py, make_report_figures.py,
                  run_validation_inference.py, analyze_validation_errors.py (see README section 6)
classification/   the earlier image-level stage, self-contained: train.py, evaluate.py, features.py, models.py, predict.py,
                  scripts/01..05, configs/
tests/            known-answer tests (metrics, masks, schedules, YOLO conversion); legacy_pixel_counter.py is a frozen reference
docs/             audits, protocol, results table, learning guide, experiment log
cluster/          Slurm job scripts and cluster notes
results/          metrics/ figures/ logs/ checkpoints/ archive/ (git-ignored: checkpoints, YOLO runs, caches)
```

There is no `configs/models/`: the architecture of a run (`arch`, `encoder`) is part of that run's experiment config, and a
separate model-definition layer would not be read by any code.

## Old to new

| before | now |
|---|---|
| `src/dataset.py` | `src/data/dataset.py` |
| `src/seg_data.py` | `src/data/segmentation.py` |
| `src/seg_train.py` | `src/training/segmentation.py` (+ `build_model` in `src/models/segmentation.py`, `config_classes` in `src/data/segmentation.py`) |
| `src/yolo_seg.py` | `src/training/yolo.py` (training) and `src/evaluation/yolo.py` (scoring) |
| `src/seg_evaluate.py` | `src/evaluation/semantic.py` |
| `src/seg_posthoc.py` | `src/evaluation/posthoc.py` |
| `src/seg_metrics.py` (`PixelCounter`) | `src/evaluation/metrics.py` (`SegmentationMetrics`); the old class is frozen in `tests/legacy_pixel_counter.py` |
| `get_device`, `set_seed` in `src/train.py` | `src/training/utils.py` |
| `src/train.py`, `evaluate.py`, `features.py`, `models.py`, `predict.py` | `classification/` |
| `scripts/01..05_*.py` | `classification/scripts/` |
| `run_benchmark.py` | `scripts/run_benchmark.py` |
| `configs/seg7_*.json`, `yolo7_*.json` | `configs/experiments/` |
| `configs/binary_*.json`, `multilabel_*.json` | `classification/configs/` |
| `configs/local.json` | `configs/dataset/local.json` |
| `configs/seg_*.json` (5 abandoned configs, no results) | removed |
| `ML_LEARNING_GUIDE.md`, `THESIS_EXTENSION.md`, `EXPERIMENT_LOG.md` | `docs/` |

Run modules with `python -m` from the project folder, for example `python -m src.training.segmentation
configs/experiments/seg7_segformer_b2.json`.
