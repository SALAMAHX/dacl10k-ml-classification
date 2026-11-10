"""Compare the canonical re-evaluation with the previously reported scores (read-only).

Reads results/metrics/canonical/<split>/canonical_summary.json and each run's old `*_val_eval.json`, prints and saves
results/metrics/canonical_comparison.md.      python scripts/summarize_canonical.py
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "results" / "metrics"
canon = json.loads((M / "canonical" / "val" / "canonical_summary.json").read_text())["results"]
CLASSES = ["Crack", "ACrack", "Efflorescence", "Rust", "Cavity", "Spalling", "ExposedRebars"]
out = []


def line(s=""):
    out.append(s); print(s)


line("| run | reported mIoU | canonical, 512 px | abs. difference | canonical, original size | change | reported Dice | canonical Dice 512 | canonical Dice original |")
line("|---|---|---|---|---|---|---|---|---|")
worst = 0.0
for name, r in canon.items():
    old = json.loads((M / f"{name}_val_eval.json").read_text())
    a, b = r["cached512"], r["original"]
    d = abs(a["macro_miou"] - old["miou"]); worst = max(worst, d)
    line(f"| {name.replace('seg7_', '').replace('tune_', '')} | {old['miou']:.4f} | {a['macro_miou']:.4f} | {d:.1e} | {b['macro_miou']:.4f} | "
         f"{b['macro_miou'] - a['macro_miou']:+.4f} | {old['mean_dice']:.4f} | {a['macro_dice']:.4f} | {b['macro_dice']:.4f} |")
pc = max(abs((a_ := canon[n]["cached512"]["per_class_iou"][c]) - old_["per_class_iou"][c])
         for n in canon for old_ in [json.loads((M / f"{n}_val_eval.json").read_text())] for c in CLASSES)
line(f"\nLargest absolute difference, 512 px canonical vs reported: mIoU {worst:.1e}; any per-class IoU {pc:.1e} (the reported per-class values are rounded to 4 decimals).")

line("\n### Three-seed statistics under both protocols (validation)\n")
line("| configuration | protocol | seed 42 | seed 7 | seed 123 | mean | sample std |")
line("|---|---|---|---|---|---|---|")
groups = {"SegFormer-B2": ["seg7_segformer_b2", "seg7_tune_b2_baseline_seed7", "seg7_tune_b2_baseline_seed123"],
          "SegFormer-B5": ["seg7_tune_b5_adamw6e-5_dec10", "seg7_tune_b5_adamw6e-5_dec10_seed7", "seg7_tune_b5_adamw6e-5_dec10_seed123"]}
vals = {}
for g, ids in groups.items():
    for prot in ("cached512", "original"):
        v = [canon[i][prot]["macro_miou"] for i in ids]; vals[(g, prot)] = v
        line(f"| {g} | {prot} | {v[0]:.4f} | {v[1]:.4f} | {v[2]:.4f} | {st.mean(v):.4f} | {st.stdev(v):.4f} |")
for prot in ("cached512", "original"):
    d = [y - x for x, y in zip(vals[("SegFormer-B2", prot)], vals[("SegFormer-B5", prot)])]
    line(f"\nB5 minus B2, {prot}: " + ", ".join(f"{x:+.4f}" for x in d) + f" (mean {st.mean(d):+.4f}); lowest B5 {min(vals[('SegFormer-B5', prot)]):.4f} vs highest B2 {max(vals[('SegFormer-B2', prot)]):.4f}")

line("\n### Per-class IoU of the five final models, original-size protocol (validation)\n")
final = [("U-Net", "seg7_unet_resnet50"), ("DeepLabV3+", "seg7_deeplabv3plus_resnet50"), ("SegFormer-B2", "seg7_segformer_b2"),
         ("SegFormer-B5", "seg7_tune_b5_adamw6e-5_dec10"), ("YOLO11m-seg", "yolo7_yolo11m")]
line("| class | " + " | ".join(n for n, _ in final) + " |")
line("|---|" + "---|" * len(final))
for c in CLASSES:
    line(f"| {c} | " + " | ".join(f"{canon[i]['original']['per_class_iou'][c]:.3f}" for _, i in final) + " |")
line("| **macro mIoU** | " + " | ".join(f"**{canon[i]['original']['macro_miou']:.3f}**" for _, i in final) + " |")
line("| macro Dice | " + " | ".join(f"{canon[i]['original']['macro_dice']:.3f}" for _, i in final) + " |")
line("| frequency-weighted IoU | " + " | ".join(f"{canon[i]['original']['frequency_weighted_iou']:.3f}" for _, i in final) + " |")
line("| micro IoU (pooled) | " + " | ".join(f"{canon[i]['original']['micro_iou_all_classes_pooled']:.3f}" for _, i in final) + " |")
line("| macro precision / recall | " + " | ".join(f"{canon[i]['original']['macro_precision']:.2f} / {canon[i]['original']['macro_recall']:.2f}" for _, i in final) + " |")
r512 = sorted(final, key=lambda t: -canon[t[1]]["cached512"]["macro_miou"]); ro = sorted(final, key=lambda t: -canon[t[1]]["original"]["macro_miou"])
line(f"\nRanking at 512 px: {' > '.join(n for n, _ in r512)}\nRanking at original size: {' > '.join(n for n, _ in ro)}")
(M / "canonical_comparison.md").write_text("\n".join(out) + "\n")
