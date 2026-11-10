# Experiment audit (Phase 1)

> Code paths in this document are those at audit time (before the 2026-11-05 restructure); `docs/REPOSITORY_LAYOUT.md` maps each old path to its new location.

Audit date: 2026-11-05. Everything below was read from the files on the cluster
(`<project-dir>/`); nothing was typed in from memory.
Nothing is pending: the last running job finished (see the post-audit update at the end).

## 1. State of the project at audit time

| item | finding |
|---|---|
| git | branch `master`, **zero commits**; every file is untracked. Nothing is versioned yet. |
| `.gitignore` | ignores `*.jpg`, `*.pt`, `results/cache/`, `results/yolo/`, `configs/local.json`. It did **not** ignore `dataset/`, so the dataset's JSON annotation files would have been committed. Fixed in Phase 6 before any commit. |
| running jobs | `t_b4_768_adamw6e-5_dec10` (SegFormer-B4, 768 px, epoch 32/40 at last check). Not touched. |
| storage | project space 212 GB of 1000 GB; **359 K of 500 K files (72 %)**. The file count, not the size, is the constraint to watch. |
| results folder | checkpoints 18 GB (34 best-epoch + 34 last-epoch files), YOLO runs 766 MB, logs 19 MB, metrics 4.3 MB. |
| recovery manifest | `results/archive/manifest_2026-11-05/`: `files_size_mtime.tsv` (634 files), `sha256_code_configs_metrics_logs.txt` (343 files), `sha256_checkpoints.txt` (50 weight files). The B4-768 files in it are an intermediate state of a run that was still training. |
| hardware | every GPU job ran on `NVIDIA A100-SXM4-40GB` (Narval); confirmed from the `nvidia-smi` line in 51 Slurm logs. |
| classification stage | scripts `scripts/01..05`, `src/train.py`, `src/evaluate.py` exist, but **the classification checkpoints, figures and the `binary_comparison.csv` / multilabel tables are not on the cluster** (only `splits.csv` is). The ResNet-18 numbers in the README (binary F1 0.528, multilabel micro-F1 0.601) could therefore **not be re-verified in this audit**. They are carried over from the README and the Mac. |

## 2. What actually ran (segmentation)

`results/experiment_registry.csv` holds one row per run, built by `scripts/build_registry.py` from configs,
metrics files, histories and the checkpoint manifest. 41 rows:

| group | scored on validation | not scored |
|---|---|---|
| baselines (U-Net, DeepLabV3+, SegFormer-B2, YOLO11m-seg) | 4 | |
| repeated seeds (B2 seeds 7, 123; B5 seeds 7, 123) | 4 | |
| hyper-parameter / size / resolution runs | 28 | 4 cancelled after 5-6 epochs (`seg7_segformer_b2_plateau_bs{4,8,16,32}`), 1 still running (B4 at 768 px) |
| **total** | **36** | **5** |

Breakdown of the 28 scored search runs: SegFormer-B2 x6 (AdamW 6e-5 with decoder-LR x10, AdamW 1e-4, Dice+BCE,
plateau scheduler, batch 16, 768 px), SegFormer-B4 x1, SegFormer-B5 x2 (seed 42 and the 50-epoch run), U-Net x6,
DeepLabV3+ x6, YOLO11m-seg x7 (6 + 1 + 2 + 6 + 6 + 7 = 28). Exact names are in the registry.

Other history recovered from `sacct`: the first submission of the four batch-size runs failed after 16 s on Nov 4
(jobs 8519899-902); the resubmission (8524747-753) was cancelled by hand after ~15 minutes, which is why those runs
have checkpoints and logs but no score. Four seed-repeat jobs for B4 (8541308/09) were cancelled before starting.

### Scores in the earlier summary, checked against the artifacts

| reported | verified value | source | verdict |
|---|---|---|---|
| ~36 experiments scored | 36 `*_val_eval.json` files | `results/metrics/` | correct |
| B5 0.412 +/- 0.003 over three seeds | 0.4118 +/- 0.0027 (0.4141, 0.4124, 0.4089) | registry | correct |
| B2 0.393 +/- 0.012 over three seeds | 0.3930 +/- 0.0124 (0.4055, 0.3808, 0.3928) | registry | correct |
| B2 baseline 0.406 / Dice 0.556 / 11.7 ms | 0.4055 / 0.5559 / 11.71 ms | `seg7_segformer_b2_val_eval.json` | correct, but it is the best of three seeds |
| DeepLabV3+ 0.366 / 0.515 / 5.4 ms | 0.3659 / 0.5149 / 5.4 ms | best of 7 runs, **a +0.003 gain over its baseline** | numbers correct; gain is inside noise |
| U-Net 0.336 / 0.487 / 7.2 ms | 0.3359 / 0.4872 / 7.2 ms | best of 7 runs, +0.003 over baseline | same |
| YOLO 0.278 / 0.408 / 11.9 ms | 0.2778 / 0.4084 / 11.9 ms | best of 8 runs, +0.004 over baseline | same |
| B5 33.2 ms | 33.2 ms (`seg_evaluate`) and 34.0 ms (clean benchmark) agree; the 56.6 ms in `seg_posthoc` was a contended measurement | METRIC_AUDIT section 5 | correct; the earlier concern is resolved |
| test set not evaluated for segmentation | no `*_test_*` metric file existed at audit time | `results/metrics/` | correct then; the locked test run was executed once afterwards (TEST_PROTOCOL.md, EXPERIMENT_SUMMARY.md) |

An independent recomputation exists for three checkpoints: `seg_posthoc.py` re-scored B2, B4 and B5 in a separate job
and obtained the same validation mIoU (0.4055, 0.4044, 0.4141). That confirms the checkpoint-to-score link, not the
metric definition (both paths use `PixelCounter`). A re-evaluation with the new canonical scorer (Slurm job `canon_val`,
`results/metrics/canonical/val/`) **reproduced all 12 checked scores to within 4.3e-06**.

## 3. Things that were wrong, missing or questionable

1. **Post-hoc analysis already existed.** `src/seg_posthoc.py` and three `*_val_posthoc.json` files (B2, B4, B5; run on
   Nov 4) contain flip test-time augmentation, cross-validated per-class thresholds, FP16 and int8 results and CPU
   latency. An earlier status message in this project called these "not started"; that was wrong. See section 5.
2. **Latency numbers disagreed between two scripts** (B5 33.2 vs 56.6 ms, B4 26.6 vs 45.0 ms; B2 11.7 vs 11.6). Cluster
   nodes are shared (another user's process was seen on the node of the evaluation job), and a clean benchmark on an
   idle GPU later reproduced the first set (B5 34.0 ms). The `seg_posthoc` values are the contended ones. The earlier
   `measure_speed` covers the network only; the benchmark in Phase 9 adds preprocessing and postprocessing.
3. **The B2 "baseline" 0.406 is the best of three seeds** (see EXPERIMENT_SUMMARY).
4. **Reported validation scores are maxima over epochs** chosen on the same validation set (optimistic by
   construction). Epoch-to-epoch noise of validation mIoU over the last 10 epochs is a median 0.004 and at most 0.012
   (`results/metrics/training_audit.csv`; 82 % of the semantic runs are at or below 0.006), so the optimism is of that order.
5. **The validation set is a random 15 % of the official training set**, so it comes from the same pool as the
   training photos. Only the "test" split (the official validation set) is a separate pool. See DATASET_AUDIT.
6. **All scores are computed on 512 x 512 squashed masks**, not at the original photo resolution (METRIC_AUDIT).
7. **YOLO is trained with its own recipe**, including automatic mixed precision (`amp: true`) and mosaic augmentation,
   while the other models train in full precision with flips and brightness/contrast only. The comparison is
   architecture-plus-recipe, not architecture alone.
8. **Five abandoned configs** with no results anywhere: `seg_unet_resnet18`, `seg_fpn_efficientnet_b4`,
   `seg_fpn_mobilenetv3`, `seg_segformer_b0`, `seg_segformer_b1`. They are not referenced by any document. Archived
   (not deleted) in Phase 6.
9. **`seg7_comparison_val.csv` is overwritten by every baseline job** (documented in the README) and is not a reliable
   table. `results/experiment_registry.csv` replaces it.
10. **README and `EXPERIMENT_LOG.md` were out of date** (state "as of 2026-11-04", noise "about 0.01", plateau experiment
    "not yet run"). The README was rewritten (the classification results moved to `classification/README.md`); the log, which
    describes the classification stage, now points to these audit documents.
11. **Two scratch directories** are present: `results/test_runs/` (smoke runs, including a validation score file for
    YOLO) and `seg7_tune_b5_adamw6e-5_dec10_snapshot_for_posthoc.pt` (a byte-identical copy of the B5 best checkpoint,
    same SHA-256, taken so post-hoc analysis could run while training continued). Neither was deleted.

## 4. Duplicate and competing code paths

| purpose | implementations found | decision |
|---|---|---|
| segmentation scoring | `src/seg_metrics.py::PixelCounter` (used for every reported number); `src/seg_posthoc.py::GridCounter` (threshold grid); new `src/evaluation/metrics.py` | the new module is canonical; tests prove it reproduces `PixelCounter` |
| YOLO instance -> semantic | inline in `src/yolo_seg.py::evaluate_split` | same policy re-implemented and tested in `src/evaluation/instances.py` |
| latency | `measure_speed` in `seg_evaluate.py` (reused by YOLO and posthoc) | to be replaced by a clean benchmark (Phase 9) |
| classification scoring | `src/evaluate.py` | untouched; kept separate from segmentation |

## 5. What the post-hoc files contain (validation only)

| checkpoint | mIoU @0.5 | + flip TTA | TTA + thresholds (2-fold CV) |
|---|---|---|---|
| SegFormer-B2 (seed 42) | 0.4055 | 0.4070 | 0.4093 |
| SegFormer-B4 | 0.4044 | 0.4075 | 0.4076 |
| SegFormer-B5 (seed 42) | 0.4141 | 0.4179 | 0.4231 |

Gains of 0.001-0.009 are smaller than the seed-to-seed spread of B2 (0.012), and these numbers are single checkpoints.
The CPU rows for B4/B5 use only 100-120 validation photos and are not comparable with the full-set rows.

## 6. Provenance of every claim

Each row of `results/experiment_registry.csv` has a `provenance` column naming the files it was built from, plus the
checkpoint SHA-256 from the manifest. Regenerate with `python scripts/build_registry.py`.

## 7. Post-audit update (2026-11-05)

* The SegFormer-B4 768 px run finished (job 8541310, 7 h 24 min): validation mIoU **0.4028**, Dice 0.5542, best epoch 23, against
  0.4044 for B4 at 512 px. The registry now has **37 scored runs** (36 at audit time) and 4 cancelled ones.
* The canonical re-evaluation was repeated after the code restructure and gave identical numbers (difference 0.0).
* The locked test run was executed once (job 8583992); see TEST_PROTOCOL.md and EXPERIMENT_SUMMARY.md.

## Update after the audit (2026-11-05, 15:56)

* SegFormer-B4 at 768 px (job 8541310) finished: best validation mIoU **0.4028** at epoch 23, Dice 0.5542, against 0.4044 for B4
  at 512 px. The registry now has **37 scored runs and 4 cancelled ones** (it had 36 scored and 1 running when the audit began). Its
  weight hash in the pre-audit manifest is an intermediate state and is not a final model.
* The canonical re-evaluation was repeated after the code restructure and gave **identical** numbers (difference 0.0e+00 for
  all 12 checked runs); the first run is kept in `results/archive/canonical_val_run1_before_restructure/`.
* The locked test evaluation was executed once (job 8583992); results in EXPERIMENT_SUMMARY.md and RESULTS_TABLE.md.
