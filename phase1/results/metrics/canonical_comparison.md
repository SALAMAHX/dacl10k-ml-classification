| run | reported mIoU | canonical, 512 px | abs. difference | canonical, original size | change | reported Dice | canonical Dice 512 | canonical Dice original |
|---|---|---|---|---|---|---|---|---|
| unet_resnet50 | 0.3328 | 0.3328 | 3.8e-06 | 0.3582 | +0.0254 | 0.4855 | 0.4855 | 0.5075 |
| unet_adamw6e-5_dec10 | 0.3359 | 0.3359 | 4.3e-06 | 0.3589 | +0.0230 | 0.4872 | 0.4872 | 0.5082 |
| deeplabv3plus_resnet50 | 0.3632 | 0.3632 | 3.9e-06 | 0.3924 | +0.0292 | 0.5155 | 0.5155 | 0.5406 |
| deeplab_adam1e-4_dicebce | 0.3659 | 0.3659 | 3.2e-06 | 0.3986 | +0.0327 | 0.5149 | 0.5149 | 0.5440 |
| segformer_b2 | 0.4055 | 0.4055 | 2.1e-06 | 0.4385 | +0.0329 | 0.5559 | 0.5559 | 0.5829 |
| b2_baseline_seed7 | 0.3808 | 0.3808 | 2.2e-07 | 0.4297 | +0.0489 | 0.5286 | 0.5286 | 0.5724 |
| b2_baseline_seed123 | 0.3928 | 0.3928 | 1.5e-07 | 0.4262 | +0.0334 | 0.5443 | 0.5443 | 0.5716 |
| b5_adamw6e-5_dec10 | 0.4141 | 0.4141 | 1.3e-06 | 0.4453 | +0.0312 | 0.5657 | 0.5657 | 0.5920 |
| b5_adamw6e-5_dec10_seed7 | 0.4124 | 0.4124 | 2.5e-06 | 0.4526 | +0.0402 | 0.5653 | 0.5653 | 0.5966 |
| b5_adamw6e-5_dec10_seed123 | 0.4089 | 0.4089 | 3.5e-07 | 0.4524 | +0.0435 | 0.5618 | 0.5618 | 0.5974 |
| yolo7_yolo11m | 0.2734 | 0.2734 | 0.0e+00 | 0.2973 | +0.0239 | 0.4032 | 0.4032 | 0.4347 |
| yolo7_adamw5e-4_cos | 0.2778 | 0.2778 | 0.0e+00 | 0.3034 | +0.0255 | 0.4084 | 0.4084 | 0.4422 |

Largest absolute difference, 512 px canonical vs reported: mIoU 4.3e-06; any per-class IoU 1.0e-04 (the reported per-class values are rounded to 4 decimals).

### Three-seed statistics under both protocols (validation)

| configuration | protocol | seed 42 | seed 7 | seed 123 | mean | sample std |
|---|---|---|---|---|---|---|
| SegFormer-B2 | cached512 | 0.4055 | 0.3808 | 0.3928 | 0.3930 | 0.0124 |
| SegFormer-B2 | original | 0.4385 | 0.4297 | 0.4262 | 0.4315 | 0.0063 |
| SegFormer-B5 | cached512 | 0.4141 | 0.4124 | 0.4089 | 0.4118 | 0.0027 |
| SegFormer-B5 | original | 0.4453 | 0.4526 | 0.4524 | 0.4501 | 0.0041 |

B5 minus B2, cached512: +0.0086, +0.0316, +0.0161 (mean +0.0188); lowest B5 0.4089 vs highest B2 0.4055

B5 minus B2, original: +0.0068, +0.0229, +0.0262 (mean +0.0186); lowest B5 0.4453 vs highest B2 0.4385

### Per-class IoU of the five final models, original-size protocol (validation)

| class | U-Net | DeepLabV3+ | SegFormer-B2 | SegFormer-B5 | YOLO11m-seg |
|---|---|---|---|---|---|
| Crack | 0.259 | 0.275 | 0.310 | 0.283 | 0.288 |
| ACrack | 0.512 | 0.589 | 0.655 | 0.698 | 0.429 |
| Efflorescence | 0.432 | 0.478 | 0.533 | 0.521 | 0.407 |
| Rust | 0.429 | 0.462 | 0.492 | 0.521 | 0.396 |
| Cavity | 0.055 | 0.059 | 0.059 | 0.105 | 0.078 |
| Spalling | 0.482 | 0.499 | 0.555 | 0.547 | 0.427 |
| ExposedRebars | 0.337 | 0.384 | 0.464 | 0.442 | 0.055 |
| **macro mIoU** | **0.358** | **0.392** | **0.438** | **0.445** | **0.297** |
| macro Dice | 0.507 | 0.541 | 0.583 | 0.592 | 0.435 |
| frequency-weighted IoU | 0.444 | 0.484 | 0.534 | 0.544 | 0.397 |
| micro IoU (pooled) | 0.424 | 0.458 | 0.506 | 0.536 | 0.398 |
| macro precision / recall | 0.55 / 0.49 | 0.56 / 0.56 | 0.60 / 0.59 | 0.64 / 0.56 | 0.56 / 0.38 |

Ranking at 512 px: SegFormer-B5 > SegFormer-B2 > DeepLabV3+ > U-Net > YOLO11m-seg
Ranking at original size: SegFormer-B5 > SegFormer-B2 > DeepLabV3+ > U-Net > YOLO11m-seg
