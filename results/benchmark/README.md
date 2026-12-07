# Standardized 19-class architecture benchmark (official val, 975 images; validation results, not test results)

Protocol (identical for every model; configs/dinov2_l_upernet_repro.yaml and configs/architecture_benchmark_19class/*.yaml): official split
(6,935 train -> 975 official val), 640 x 640 squash, 19 independent sigmoids, BCE + Dice, h-flip + CutMix 0.5, cosine schedule with a
1,500-iteration warm-up, 80 epochs, effective batch 32, threshold 0.5, dataset-level IoU over valid pixels. Only the model and its optimiser
settings differ (documented in each config). Two checkpoints per model:
  * best epoch  = highest 19-class val mIoU during training (the literature protocol; selected ON the official val -> optimistic)
  * epoch 80    = the fixed last epoch (no selection)
mIoU 7 = mean IoU of the 7 defect classes (Crack, ACrack, Efflorescence, Rust, Cavity, Spalling, ExposedRebars) from the SAME 19-class output.
Per class: IoU, precision, recall, F1. Cost: parameters, GFLOPs per 640 x 640 image, latency (batch 1, bf16), throughput (batch 16),
inference memory (batch 16), training peak memory and training time (from the run logs). Paired image bootstrap (1,000 resamples) of every
model minus DINOv2-L/14 + UPerNet at the same checkpoint type. Missing runs are skipped (the report is re-run when they finish).
Check: every computed mIoU 19 must match the training log at that epoch (same images, same code).

## Accuracy (%, threshold 0.5)
| Model | Checkpoint (epoch) | mIoU 19 | mIoU 7 | mean precision / recall 19 | Crack | ACrack | Efflorescence | Rust | Cavity | Spalling | ExposedRebars | Crack clDice |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| U-Net R50 | best epoch (78) | **35.72** | **33.98** | 59.20 / 44.99 | 28.05 | 42.99 | 33.07 | 39.14 | 15.30 | 39.03 | 40.31 | 0.522 |
| U-Net R50 | epoch 80 (80) | **35.68** | **34.09** | 59.97 / 44.52 | 27.96 | 43.36 | 32.97 | 39.55 | 15.41 | 39.50 | 39.91 | 0.520 |
| DeepLabV3+ R50 | best epoch (47) | **37.70** | **34.17** | 58.11 / 49.90 | 27.52 | 49.27 | 31.91 | 37.85 | 18.31 | 38.70 | 35.61 | 0.516 |
| DeepLabV3+ R50 | epoch 80 (80) | **37.36** | **35.40** | 61.24 / 46.84 | 27.74 | 47.58 | 33.99 | 39.21 | 19.91 | 40.02 | 39.32 | 0.524 |
| SegFormer-B2 | best epoch (69) | **42.31** | **39.22** | 64.87 / 52.35 | 29.94 | 55.20 | 38.53 | 44.74 | 18.84 | 43.32 | 43.94 | 0.549 |
| SegFormer-B2 | epoch 80 (80) | **42.11** | **38.80** | 65.53 / 51.53 | 29.69 | 54.19 | 38.36 | 44.63 | 18.32 | 43.41 | 43.03 | 0.546 |
| DINOv2-L/14 + UPerNet | best epoch (71) | **49.01** | **44.56** | 71.53 / 57.56 | 33.16 | 57.07 | 43.54 | 50.87 | 24.07 | 47.32 | 55.87 | 0.602 |
| DINOv2-L/14 + UPerNet | epoch 80 (80) | **48.82** | **44.35** | 71.72 / 57.22 | 32.24 | 56.79 | 43.36 | 50.76 | 24.08 | 47.30 | 55.93 | 0.591 |

## Paired bootstrap against DINOv2-L/14 + UPerNet (percentage points)
| Model minus DINOv2-L/14 + UPerNet | Checkpoint | Δ mIoU 19 (95 % CI) | Δ mIoU 7 (95 % CI) | Δ Crack IoU (95 % CI) |
|---|---|---|---|---|
| U-Net R50 | best epoch | -13.29 [-15.18, -11.46] | -10.57 [-13.25, -7.69] | -5.11 [-7.89, -2.34] |
| U-Net R50 | epoch 80 | -13.14 [-15.03, -11.27] | -10.26 [-12.93, -7.38] | -4.27 [-7.09, -1.56] |
| DeepLabV3+ R50 | best epoch | -11.31 [-13.14, -9.59] | -10.39 [-12.89, -7.84] | -5.64 [-8.11, -3.22] |
| DeepLabV3+ R50 | epoch 80 | -11.46 [-13.34, -9.67] | -8.95 [-11.26, -6.52] | -4.50 [-6.94, -2.07] |
| SegFormer-B2 | best epoch | -6.70 [-8.22, -5.22] | -5.34 [-7.63, -2.97] | -3.22 [-5.39, -1.26] |
| SegFormer-B2 | epoch 80 | -6.71 [-8.22, -5.19] | -5.55 [-7.95, -3.18] | -2.55 [-4.75, -0.66] |

## Computational cost
| Model | Params (M) | GFLOPs (640²) | Latency bs 1 (ms) | Throughput bs 16 (img/s) | Inference memory bs 16 (GB) | Training peak memory (GB) | Training time (h) |
|---|---|---|---|---|---|---|---|
| U-Net R50 | 32.5 | 68 | 15.5 | 195.1 | 2.1 | 12.3 | 3.5 |
| DeepLabV3+ R50 | 26.7 | 57 | 14.9 | 218.7 | 2.0 | 10.9 | 3.4 |
| SegFormer-B2 | 27.4 | 98 | 33.9 | 111.0 | 12.5 | 24.6 | 5.5 |
| DINOv2-L/14 + UPerNet | 351.3 | 1370 | 54.3 | 24.1 | 14.5 | 32.5 | 24.9 |

## Per-class IoU (precision / recall), epoch 80, %
| Class | U-Net R50 | DeepLabV3+ R50 | SegFormer-B2 | DINOv2-L/14 + UPerNet |
|---|---|---|---|---|
| **Crack** | 27.96 (51.51 / 37.96) | 27.74 (50.46 / 38.12) | 29.69 (49.98 / 42.24) | 32.24 (59.42 / 41.33) |
| **ACrack** | 43.36 (65.90 / 55.91) | 47.58 (61.08 / 68.28) | 54.19 (74.60 / 66.45) | 56.79 (78.30 / 67.40) |
| Wetspot | 20.28 (38.10 / 30.24) | 23.27 (42.19 / 34.16) | 24.40 (44.95 / 34.80) | 27.24 (61.20 / 32.93) |
| **Efflorescence** | 32.97 (66.34 / 39.59) | 33.99 (67.78 / 40.54) | 38.36 (68.23 / 46.70) | 43.36 (74.04 / 51.13) |
| **Rust** | 39.55 (68.64 / 48.27) | 39.21 (69.00 / 47.60) | 44.63 (69.74 / 55.35) | 50.76 (77.06 / 59.80) |
| Rockpocket | 12.29 (24.23 / 19.96) | 11.00 (35.35 / 13.78) | 12.02 (30.69 / 16.50) | 16.37 (42.48 / 21.02) |
| Hollowareas | 46.69 (73.53 / 56.12) | 52.27 (76.58 / 62.21) | 53.68 (75.23 / 65.21) | 66.72 (82.47 / 77.74) |
| **Cavity** | 15.41 (29.11 / 24.66) | 19.91 (34.24 / 32.25) | 18.32 (39.91 / 25.30) | 24.08 (62.36 / 28.17) |
| **Spalling** | 39.50 (65.48 / 49.89) | 40.02 (62.43 / 52.72) | 43.41 (64.63 / 56.93) | 47.30 (69.18 / 59.92) |
| Graffiti | 55.74 (85.18 / 61.72) | 54.84 (84.55 / 60.95) | 62.45 (88.27 / 68.10) | 65.27 (88.95 / 71.03) |
| Weathering | 36.19 (54.41 / 51.94) | 35.62 (55.23 / 50.08) | 40.18 (61.51 / 53.67) | 43.09 (68.56 / 53.70) |
| Restformwork | 31.81 (68.54 / 37.25) | 30.82 (67.00 / 36.34) | 37.36 (71.69 / 43.83) | 42.05 (73.55 / 49.54) |
| **ExposedRebars** | 39.91 (67.16 / 49.59) | 39.32 (64.29 / 50.31) | 43.03 (66.54 / 54.91) | 55.93 (72.56 / 70.94) |
| Bearing | 51.96 (83.06 / 58.12) | 59.64 (85.29 / 66.48) | 64.65 (85.60 / 72.53) | 78.10 (91.32 / 84.37) |
| EJoint | 39.34 (65.59 / 49.57) | 41.67 (68.70 / 51.43) | 57.45 (77.57 / 68.90) | 74.67 (86.27 / 84.75) |
| Drainage | 42.54 (74.00 / 50.01) | 50.37 (75.21 / 60.40) | 59.22 (78.68 / 70.54) | 71.29 (82.68 / 83.81) |
| PEquipment | 65.15 (81.57 / 76.40) | 65.98 (80.31 / 78.71) | 72.10 (83.73 / 83.85) | 79.90 (88.86 / 88.80) |
| JTape | 30.60 (63.58 / 37.11) | 29.18 (64.52 / 34.76) | 39.48 (70.34 / 47.37) | 48.93 (77.56 / 57.01) |
| WConccor | 6.65 (13.43 / 11.64) | 7.45 (19.38 / 10.80) | 5.52 (43.11 / 5.95) | 3.45 (25.92 / 3.83) |

## Training configurations
| Model | Config | Encoder LR | Decoder LR | Batch x accum | Weight decay | Epochs | Warm-up (it) | Loss | Augmentation |
|---|---|---|---|---|---|---|---|---|---|
| U-Net R50 | `configs/architecture_benchmark_19class/unet_r50_19class.yaml` | 0.0001 | 0.001 | 16 x 2 | 0.01 | 80 | 1500 | bce_dice | flip + CutMix 0.5 |
| DeepLabV3+ R50 | `configs/architecture_benchmark_19class/deeplabv3plus_r50_19class.yaml` | 0.0001 | 0.001 | 16 x 2 | 0.01 | 80 | 1500 | bce_dice | flip + CutMix 0.5 |
| SegFormer-B2 | `configs/architecture_benchmark_19class/segformer_b2_19class.yaml` | 6e-05 | 0.0006 | 16 x 2 | 0.01 | 80 | 1500 | bce_dice | flip + CutMix 0.5 |
| DINOv2-L/14 + UPerNet | `configs/dinov2_l_upernet_repro.yaml` | 2e-05 | 0.0002 | 8 x 4 | 0.01 | 80 | 1500 | bce_dice | flip + CutMix 0.5 |
