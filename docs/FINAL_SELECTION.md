# Final model selection (Phase 8, written before any test-split evaluation)

Machine-readable copy: `configs/experiments/final_models.json` (used by the figures, the benchmark and the test run).
This document uses **validation results only**. No segmentation model has been run on the test split, and no test result
informed this selection; no file named `*_test_*` exists under `results/metrics/`. What was looked at on the test split
(descriptive label statistics; the earlier classification stage) is disclosed in TEST_PROTOCOL.md.

## Rule (declared now, applied mechanically)

1. For each architecture the starting point is its **baseline recipe** (the recipe that was run first and treated as
   the reference: Adam 1e-4 for U-Net, DeepLabV3+ and SegFormer-B2; Ultralytics defaults for YOLO; for SegFormer-B5, whose
   only recipe is AdamW 6e-5 with a decoder learning rate x10, that recipe).
2. A tuned configuration **replaces** the baseline only if its validation mIoU is higher by **more than 0.0124**, the
   standard deviation measured over three seeds of the SegFormer-B2 baseline. A smaller difference cannot be told apart
   from seed noise, so it is not treated as an improvement. This follows the project rule not to treat minor validation
   improvements as proven.
3. The checkpoint is the **seed-42 run** of the chosen configuration, at the epoch that had the best validation mIoU
   (saved by the training code). Decision threshold 0.5 for every class, no test-time augmentation, no per-class
   thresholds. (Post-hoc thresholds and flip averaging exist for B2/B4/B5 in `*_val_posthoc.json` and gave +0.001 to
   +0.009; they are not part of the locked protocol.)
4. Only these five checkpoints are evaluated on the test split, once each. Other seeds are not evaluated on test.

The rule was fixed during this audit, after the validation numbers were known but before any
test-split evaluation, and it uses no test information. If a different rule is preferred (for example "highest
validation mIoU among all tuned runs"), it must be chosen **before** the test run, and the choice would then change three
of the five rows below.

## Result of applying the rule

| architecture | baseline recipe (val mIoU) | best tuned run (val mIoU) | difference | replaces baseline? | **final checkpoint** |
|---|---|---|---|---|---|
| U-Net (ResNet-50) | 0.3328 | 0.3359 (AdamW 6e-5, decoder x10) | +0.0031 | no | `seg7_unet_resnet50` |
| DeepLabV3+ (ResNet-50) | 0.3632 | 0.3659 (Dice + BCE) | +0.0027 | no | `seg7_deeplabv3plus_resnet50` |
| SegFormer-B2 | 0.4055 (3-seed mean 0.3930) | 0.4026 at 768 px is the best variant; the baseline itself is the best | 0 | no | `seg7_segformer_b2` |
| SegFormer-B5 | 0.4141 (3-seed mean 0.4118) | single recipe | n/a | n/a | `seg7_tune_b5_adamw6e-5_dec10` |
| YOLO11m-seg | 0.2734 | 0.2778 (AdamW 5e-4, cosine) | +0.0044 | no | `yolo7_yolo11m` |

Notes

* SegFormer-B4 is not a final model (it was a size-trend run); it is not evaluated on test.
* The seed-42 B2 checkpoint (0.4055) is the best of three seeds and so is the most optimistic B2 checkpoint on
  validation. It is kept because the rule fixes the seed in advance; the expected B2 level is the three-seed mean
  (0.393). On test, B2 can therefore be expected to fall somewhat below its validation score by regression to the mean,
  and that must not be read as a failure of the protocol.
* Choosing the baselines for U-Net, DeepLabV3+ and YOLO means the headline table shows slightly lower validation
  numbers (0.333 / 0.363 / 0.273) than the best-tuned numbers quoted earlier (0.336 / 0.366 / 0.278). Both are reported;
  the difference between them is noise.
* U-Net, DeepLabV3+ and B2 baselines were trained for 30 epochs and the others for 40 or 100. The comparison is
  between architecture-plus-recipe, as stated in EXPERIMENT_AUDIT.md.
