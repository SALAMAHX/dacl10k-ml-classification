# Test run log (append-only)

## 2026-11-05T15:04:35-05:00 - submitted job 8583992

Command: `sbatch ... cluster/evaluate.sh --split test --confirm-test --models seg7_unet_resnet50 seg7_deeplabv3plus_resnet50 seg7_segformer_b2 seg7_tune_b5_adamw6e-5_dec10 yolo7_yolo11m`

Preconditions: `results/metrics/test/PRECONDITIONS.json` (all passed).

Checkpoint SHA-256 (checked against the pre-audit manifest):

    bd9e2eae66629acea7add757353cdf8940c14f88c0b3845434868e584f832095  results/checkpoints/seg7_unet_resnet50.pt
    3fd526589e10144572011b47407cd780cfc7862b41558b318326cce027f81161  results/checkpoints/seg7_deeplabv3plus_resnet50.pt
    e85e722e7b9f24d20cde41abc4d8b6127afe74620b477c5fea69eb00cc5e087a  results/checkpoints/seg7_segformer_b2.pt
    95b8809cc81c3ffa3f6a8018451f8c3a7938c813ee6100917a8c271ea78e3495  results/checkpoints/seg7_tune_b5_adamw6e-5_dec10.pt
    5d5e171a73820bd00b6f6a5e022f34b4d89227432a6e0a51ef4cf89292dec15c  results/yolo/yolo7_yolo11m/weights/best.pt

## 2026-11-05T15:14:05-05:00 - job 8583992 finished (COMPLETED, 4 min 46 s)

Output: `results/metrics/canonical/test/` (per-class tables, co-occurrence matrices, `canonical_summary.json`). Single run; no re-run, no change after seeing the numbers.

## Note on PRECONDITIONS.json

The gate (`scripts/check_test_preconditions.py`) printed ALL PRECONDITIONS PASSED before job 8583992 was submitted (all hash, test,
reproduction, document and unit-test checks passed). It was run again after the test results existed, which overwrote
`PRECONDITIONS.json`; the file now shows only the check "no test-split result file exists yet (still blind)" as failed, which is
the expected state after the test run. The pre-test result is recorded here, not in that file.
