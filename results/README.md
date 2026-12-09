# Results

These are the reported results as produced by the original research code. All are on the **official dacl10k validation split** (975 images); none is a test result (the project's held-out test result is the stage-1 evaluation in `phase1/`). Each model or arm was trained with one seed (42).

The release scripts in `scripts/` reproduce these files. On the same inputs and checkpoints they give bit-identical outputs to the original code (see the main README, "Verification"). They write the same quantities. Some column names and file layouts differ slightly. The `README.md` files inside the subfolders are the original reports, and the script paths they mention refer to the original research repository.

| Folder / file | Content | Regenerate with |
|---|---|---|
| `dataset/` | class frequency and label-region sizes, train and val | `scripts/dataset_stats.py` |
| `reproduction/` | DINOv2-L/14 + UPerNet against Khan & Kromanis (2026) | `scripts/evaluate.py --keys dinov2_best,dinov2_ep80` |
| `benchmark/` | 4 architectures: mIoU 19 / 7, per-class IoU / P / R / F1, cost, bootstrap against DINOv2 | `scripts/evaluate.py --cost` |
| `failure_analysis/` | detection by region size, crack width, thresholds, error types | `scripts/failure_analysis.py` |
| `failure_analysis/small_region_*.csv` | share of label pixels in small regions (640-px val labels, 8-connected) and the IoU bound of the report (Eq. 2, Table IV) | bound = share × IoU / recall, from `benchmark/per_class.csv` |
| `inference_resolution/` | higher-resolution and tiled inference (negative result) | `scripts/inference_resolution.py` |
| `tta_thresholds/` | flip TTA and class thresholds (negative result) | `scripts/inference_tta_thresholds.py` |
| `cropping_study/` | defect-aware cropping against the matched baseline, and the predefined decision rule (**FAIL**) | `scripts/cropping_study.py` |
| `cropping_study/tta_thresholds/` | the cropping arms under the published inference conditions | `scripts/inference_tta_thresholds.py --keys crop_baseline,crop_defect` |
| `comparison_with_published.csv` | our models against Khan & Kromanis (2026), Tables 1–2, under the same inference conditions | derived from the rows above |
| `training_logs/` | per-epoch `metrics.csv` of the six training runs | written by `scripts/train.py` |
| `qualitative/` | per-image scores and the rule-based selection of the images in fig11 | `scripts/qualitative.py --reselect` |

All figures in `figures/` are drawn from these files by `scripts/make_figures.py` (fig11: `scripts/qualitative.py`). Stage-1 results (classification baselines, 7-class segmentation, the held-out test) are in `phase1/results/`.

**Note on augmentation.** The original `benchmark/README.md` says every model used "h-flip + CutMix". That is true only for DINOv2-L/14 + UPerNet. SegFormer-B2, U-Net and DeepLabV3+, and both cropping-study arms, were trained with `zoom_flip_color` + CutMix (main README, "Known issue"). The numbers are correct for what was run.
