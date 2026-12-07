### Baseline recipe vs best tuned run, per architecture (validation, seed 42 unless noted)

| architecture | runs | baseline recipe mIoU | best run mIoU | difference | best run |
|---|---|---|---|---|---|
| unet-resnet50 | 7 | 0.3328 | 0.3359 | +0.0031 | tune_unet_adamw6e-5_dec10 |
| deeplabv3plus-resnet50 | 7 | 0.3632 | 0.3659 | +0.0027 | tune_deeplab_adam1e-4_dicebce |
| segformer-b2 | 7 | 0.4055 | 0.4055 | +0.0000 | segformer_b2 |
| segformer-b4 | 2 | n/a (no earlier recipe) | 0.4044 |  | tune_b4_adamw6e-5_dec10 |
| segformer-b5 | 2 | n/a (no earlier recipe) | 0.4141 |  | tune_b5_adamw6e-5_dec10 |
| yolo11m-seg | 8 | 0.2734 | 0.2778 | +0.0044 | yolo7_tune_adamw5e-4_cos |

### Repeated runs: seeds 42 / 7 / 123 (validation)

| configuration | seed 42 | seed 7 | seed 123 | mean | sample std (n-1) | min-max |
|---|---|---|---|---|---|---|
| SegFormer-B2 (baseline recipe) | 0.4055 | 0.3808 | 0.3928 | 0.3930 | 0.0124 | 0.3808-0.4055 |
| SegFormer-B5 (AdamW 6e-5, decoder x10) | 0.4141 | 0.4124 | 0.4089 | 0.4118 | 0.0027 | 0.4089-0.4141 |

B5 minus B2 with the same seed number: +0.0086, +0.0316, +0.0161  (mean +0.0188; all three positive: True). Lowest B5 run 0.4089 vs highest B2 run 0.4055: every B5 run is above every B2 run: True. (Same seed number does not mean the same initialisation or data order across architectures, so the pairing is only nominal.)
Mean Dice: SegFormer-B2 0.5429, SegFormer-B5 0.5643

### Per-class IoU, mean over 3 seeds (validation)

| class | SegFormer-B2 | SegFormer-B5 | B5 minus B2 |
|---|---|---|---|
| Crack | 0.282 | 0.293 | +0.012 |
| ACrack | 0.668 | 0.700 | +0.032 |
| Efflorescence | 0.457 | 0.448 | -0.010 |
| Rust | 0.429 | 0.444 | +0.014 |
| Cavity | 0.095 | 0.130 | +0.035 |
| Spalling | 0.446 | 0.454 | +0.008 |
| ExposedRebars | 0.374 | 0.414 | +0.040 |

### SegFormer-B2 variants against the baseline's seed band (0.3930 +/- 0.0124)

| run | val mIoU | inside mean +/- 1 std |
|---|---|---|
| b2_768_adamw6e-5_dec10 | 0.4026 | yes |
| b2_adamw6e-5_dec10 | 0.3928 | yes |
| b2_baseline_seed123 | 0.3928 | yes |
| b2_adamw1.2e-4_dec10_bs16 | 0.3917 | yes |
| b2_adam1e-4_dicebce | 0.3911 | yes |
| b2_adamw1e-4 | 0.3872 | yes |
| b2_adam1e-4_plateau | 0.3837 | yes |
| b2_baseline_seed7 | 0.3808 | yes |
