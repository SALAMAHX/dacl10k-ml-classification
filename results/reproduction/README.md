# DINOv2-L + UPerNet: reproduction of Khan & Kromanis (2026)

Run `dinov2_l_upernet_repro_s42__20261127_190936` (checkpoint `best_ep071_miou0.4901.pt`, outside the repository). Best epoch 71 of 80, selected on the validation set as in the paper.
Protocol: trained on all 6,935 train images; official val (975 images); 640 x 640; threshold 0.5; dataset-level IoU per class; no TTA (paper Table 1).

| | Ours | Paper |
|---|---|---|
| mIoU, 19 classes | **49.01 %** | 49.16 % |
| mIoU, 7 defect classes | **44.56 %** | — |
| Crack IoU / precision / recall / F1 | 33.16 / 57.43 / 43.97 / 49.81 % | — |
| Crack clDice | 0.602 | — |
| Crack fragments per detected crack | 1.65 (share fragmented 0.35) | — |

## Comparison
| Model | Protocol | mIoU 19 (%) | mIoU 7 (%) | Crack IoU (%) |
|---|---|---|---|---|
| dacl10k baseline, 512 px, 10 epochs (published) | A | 34.60 | — | — |
| SegFormer-B2 (published) | A | 42.17 | — | — |
| DINOv2-L + UPerNet (published) | A | 49.16 | — | — |
| DINOv2-L + UPerNet (ours) | A | 49.01 | 44.56 | 33.16 |

Protocol A: all train -> official val (975), 640x640, thr 0.5, 19 classes. Exception: the published dacl10k baseline score 34.60 is the dacl-challenge development-leaderboard score (Flotzinger et al., WACVW 2024; Khan & Kromanis list it in their "Dev" column). Our reading of the challenge paper is that this leaderboard was scored on the held-out testdev split, not on the official validation split; the CSV files in this folder keep the label they were generated with.

## Model and compute (NVIDIA RTX A6000)
| Parameters | GFLOPs (640²) | Latency, batch 1 | Throughput, batch 16 | Inference memory, batch 1 | Peak training memory (batch 8) | Training time |
|---|---|---|---|---|---|---|
| 351.3 M | 1370 | 52.9 ms | 24.5 img/s | 1.53 GB | 32.5 GB | 24.9 h |

## Files
- `per_class.csv`: IoU, precision, recall, F1 for the 19 classes (`defect_class_7` marks the 7 defect classes).
- `metrics.json`: every number above. `comparison.csv`: the comparison table.
- Per-epoch training log: `results/training_logs/dinov2_l_upernet_s42.csv`.
