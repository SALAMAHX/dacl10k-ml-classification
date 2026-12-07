# Locked test protocol (Phase 8)

The "test" split is the 975 photos of the official DACL10K `validation` folder. (The official DACL10K *test* set is on a
closed evaluation server, so numbers here are **not comparable** with published leaderboard scores.) All 975 photos have
polygon annotations (verified in DATASET_AUDIT), so test metrics can be computed.

## What is fixed before the test is opened

| item | fixed value | where recorded |
|---|---|---|
| models | one checkpoint per architecture: U-Net, DeepLabV3+, SegFormer-B2, SegFormer-B5, YOLO11m-seg | `configs/experiments/final_models.json`, FINAL_SELECTION.md |
| checkpoint identity | SHA-256 of each file, recorded before the audit changed anything | `results/archive/manifest_2026-11-05/sha256_checkpoints.txt` |
| decision rule | probability >= 0.5 for every class (YOLO: confidence >= 0.25), no per-class thresholds, no test-time augmentation | FINAL_SELECTION.md |
| scorer | `src/evaluation/metrics.py`, reproduces every reported validation score to 4.3e-06 | METRIC_AUDIT.md section 4 |
| protocols | original photo size (primary) and 512 x 512 (secondary, for continuity) | METRIC_AUDIT.md section 3 |
| number of looks | **one** run for the five models | this file |

## What has already been looked at on the test split (disclosure)

* The dataset audit (`scripts/audit_dataset.py`) read the test photos' **annotation files and image hashes** to report
  descriptive statistics: number of photos, class mix per split, overlap between classes, and the share of near-duplicates
  of training photos. This is label and image information, not model output.
* **No segmentation model has ever been run on the test photos** (no file `*_test_*` exists under `results/metrics/`),
  and none of the descriptive numbers above was used to choose checkpoints, thresholds, preprocessing or the selection rule.
* **The earlier classification stage did score on these same 975 photos.** The ResNet-18 and classical models (image-level
  "is there a Crack?" and 19-label tasks, run on the Mac) reported test results, as the README of that stage states. They are
  different models for a different task, and none of their numbers fed into any segmentation decision, but the photos are
  not unseen in the sense of "never evaluated by anything". A reader who wants a strictly untouched set must treat this as a
  limitation.
* The cached 512 px photos and masks of the test split exist because the caching step builds all splits; they were not
  read by any training or tuning code.

## Rules

1. The test split is opened **once**, by `scripts/evaluate_models.py --split test --confirm-test`, and only after
   `scripts/check_test_preconditions.py` exits with success (hash check, unit tests, validation reproduction, blind check).
2. Nothing is changed in response to test numbers: not the checkpoint, the threshold, the preprocessing, the metric, the
   selection of models or the choice of which numbers to show. If a bug is found afterwards, it is reported with its
   effect; the test is not re-run to "fix" the table.
3. Validation and test results live in different files and folders: `results/metrics/canonical/val/` and
   `results/metrics/canonical/test/`; figures from test carry the word TEST in their title.
4. Other seeds (B2 and B5 seeds 7 and 123) are **not** evaluated on test. Only the five final checkpoints are.
5. Expectations stated in advance: scores on test will differ from validation (different pool, different class mixture:
   DATASET_AUDIT section 4). SegFormer-B2's seed-42 checkpoint is the luckiest of its three seeds on validation, so some
   drop for B2 relative to B5 is expected by regression to the mean; it would not by itself indicate a problem.

## Command (run exactly this)

```bash
python scripts/check_test_preconditions.py            # must print ALL PRECONDITIONS PASSED
sbatch --account=<allocation>_gpu --partition=gpubase_bygpu_b2 --gres=gpu:a100:1 --time=0-03:00 \
       --job-name=test_final cluster/evaluate.sh --split test --confirm-test --models \
       seg7_unet_resnet50 seg7_deeplabv3plus_resnet50 seg7_segformer_b2 \
       seg7_tune_b5_adamw6e-5_dec10 yolo7_yolo11m
```

Every executed test run is appended to `results/metrics/test/TEST_RUN_LOG.md` (date, job id, command, checkpoint hashes).

## Outcome

The run was executed once (job 8583992, 2026-11-05, COMPLETED). Results: `docs/RESULTS_TABLE.md`, `docs/EXPERIMENT_SUMMARY.md`
(section "Test results"), `results/metrics/canonical/test/`. Nothing was changed afterwards.
