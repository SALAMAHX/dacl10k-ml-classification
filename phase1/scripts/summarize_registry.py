"""Compute the comparison numbers used in docs/EXPERIMENT_SUMMARY.md straight from the registry.

Prints Markdown tables and writes them to results/metrics/experiment_summary_tables.md so the
documents never contain a hand-typed number.   python scripts/summarize_registry.py
"""
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CLASSES = ["Crack", "ACrack", "Efflorescence", "Rust", "Cavity", "Spalling", "ExposedRebars"]
rows = [r for r in csv.DictReader(open(RES / "experiment_registry.csv")) if r["status"].startswith("completed")]
by_id = {r["experiment_id"]: r for r in rows}
f = lambda r, k: float(r[k])
out = []


def line(s=""):
    out.append(s); print(s)


def mean_sd(vals):
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else float("nan"))


# ---- 1. per architecture: baseline vs best tuned run ----------------------------------------------------------
line("### Baseline recipe vs best tuned run, per architecture (validation, seed 42 unless noted)\n")
line("| architecture | runs | baseline recipe mIoU | best run mIoU | difference | best run |")
line("|---|---|---|---|---|---|")
BASE = {"unet-resnet50": "seg7_unet_resnet50", "deeplabv3plus-resnet50": "seg7_deeplabv3plus_resnet50",
        "segformer-b2": "seg7_segformer_b2", "yolo11m-seg": "yolo7_yolo11m"}
for arch in ["unet-resnet50", "deeplabv3plus-resnet50", "segformer-b2", "segformer-b4", "segformer-b5", "yolo11m-seg"]:
    runs = [r for r in rows if r["architecture"] == arch and "_seed" not in r["experiment_id"]]
    best = max(runs, key=lambda r: f(r, "val_miou"))
    base = by_id.get(BASE.get(arch, ""))
    b = f"{f(base, 'val_miou'):.4f}" if base else "n/a (no earlier recipe)"
    d = f"{f(best, 'val_miou') - f(base, 'val_miou'):+.4f}" if base else ""
    line(f"| {arch} | {len(runs)} | {b} | {f(best, 'val_miou'):.4f} | {d} | {best['experiment_id'].replace('seg7_', '')} |")

# ---- 2. seed statistics -----------------------------------------------------------------------------------------
seeds = {"SegFormer-B2 (baseline recipe)": ["seg7_segformer_b2", "seg7_tune_b2_baseline_seed7", "seg7_tune_b2_baseline_seed123"],
         "SegFormer-B5 (AdamW 6e-5, decoder x10)": ["seg7_tune_b5_adamw6e-5_dec10", "seg7_tune_b5_adamw6e-5_dec10_seed7", "seg7_tune_b5_adamw6e-5_dec10_seed123"]}
line("\n### Repeated runs: seeds 42 / 7 / 123 (validation)\n")
line("| configuration | seed 42 | seed 7 | seed 123 | mean | sample std (n-1) | min-max |")
line("|---|---|---|---|---|---|---|")
vals, dice = {}, {}
for k, ids in seeds.items():
    v = [f(by_id[i], "val_miou") for i in ids]; vals[k] = v
    dice[k] = [f(by_id[i], "val_dice") for i in ids]
    m, s = mean_sd(v)
    line(f"| {k} | {v[0]:.4f} | {v[1]:.4f} | {v[2]:.4f} | {m:.4f} | {s:.4f} | {min(v):.4f}-{max(v):.4f} |")
b2, b5 = list(vals.values())
diffs = [y - x for x, y in zip(b2, b5)]
line(f"\nB5 minus B2 with the same seed number: {', '.join(f'{d:+.4f}' for d in diffs)}  (mean {st.mean(diffs):+.4f}; "
     f"all three positive: {all(d > 0 for d in diffs)}). Lowest B5 run {min(b5):.4f} vs highest B2 run {max(b2):.4f}: "
     f"every B5 run is above every B2 run: {min(b5) > max(b2)}. (Same seed number does not mean the same "
     f"initialisation or data order across architectures, so the pairing is only nominal.)")
line("Mean Dice: " + ", ".join(f"{k.split(' (')[0]} {st.mean(v):.4f}" for k, v in dice.items()))

# ---- 3. per-class: B2 vs B5, mean over three seeds ------------------------------------------------------------
line("\n### Per-class IoU, mean over 3 seeds (validation)\n")
line("| class | SegFormer-B2 | SegFormer-B5 | B5 minus B2 |")
line("|---|---|---|---|")
for c in CLASSES:
    m2 = st.mean(f(by_id[i], f"iou_{c}") for i in seeds["SegFormer-B2 (baseline recipe)"])
    m5 = st.mean(f(by_id[i], f"iou_{c}") for i in seeds["SegFormer-B5 (AdamW 6e-5, decoder x10)"])
    line(f"| {c} | {m2:.3f} | {m5:.3f} | {m5 - m2:+.3f} |")

# ---- 4. every B2 hyper-parameter variant vs the 3-seed band --------------------------------------------------
m2, s2 = mean_sd(b2)
line(f"\n### SegFormer-B2 variants against the baseline's seed band ({m2:.4f} +/- {s2:.4f})\n")
line("| run | val mIoU | inside mean +/- 1 std |")
line("|---|---|---|")
for r in sorted([r for r in rows if r["architecture"] == "segformer-b2" and r["group"] != "baseline"], key=lambda r: -f(r, "val_miou")):
    v = f(r, "val_miou")
    line(f"| {r['experiment_id'].replace('seg7_tune_', '')} | {v:.4f} | {'yes' if abs(v - m2) <= s2 else 'no'} |")
(RES / "metrics" / "experiment_summary_tables.md").write_text("\n".join(out) + "\n")
