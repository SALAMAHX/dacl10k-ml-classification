"""Draw every data figure of the paper from the result files in results/ (CPU only, no model, no dataset).

  python scripts/make_figures.py [--out figures]

Writes figNN_<name>.pdf and .png. Inputs (all committed):
  fig01, fig02  results/dataset/class_distribution_19.csv, region_sizes_19.csv
  fig03         results/benchmark/metrics.json (parameter counts; the rest is a schematic)
  fig04         results/training_logs/<model>_s42.csv (per-epoch validation log)
  fig05, fig06  results/benchmark/per_class.csv, comparison.csv, metrics.json (cost)
  fig07, fig08  results/failure_analysis/size_detection.csv
  fig09         results/failure_analysis/crack_width_centreline.csv
  fig10         results/failure_analysis/threshold_per_class.csv
  fig12         results/inference_resolution/per_condition.csv
  fig13         results/tta_thresholds/summary.csv
  fig14         results/cropping_study/decision_phase1.json
fig11 (qualitative examples, JPEG) needs the checkpoints and the dataset: scripts/qualitative.py.
All numbers are on the official validation split (975 images). Figures with one model per class use the epoch-80 checkpoints."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RES = ROOT / "results"
CL = ['Crack', 'ACrack', 'Wetspot', 'Efflorescence', 'Rust', 'Rockpocket', 'Hollowareas', 'Cavity', 'Spalling', 'Graffiti', 'Weathering',
      'Restformwork', 'ExposedRebars', 'Bearing', 'EJoint', 'Drainage', 'PEquipment', 'JTape', 'WConccor']
T7 = ['Crack', 'ACrack', 'Efflorescence', 'Rust', 'Cavity', 'Spalling', 'ExposedRebars']
NCL = len(CL)
REF = "DINOv2-L/14 + UPerNet"
MODELS = ["U-Net R50", "DeepLabV3+ R50", "SegFormer-B2", REF]                                     # names used in results/benchmark
LOGS = {"U-Net R50": "unet_r50_s42", "DeepLabV3+ R50": "deeplabv3plus_r50_s42", "SegFormer-B2": "segformer_b2_s42", REF: "dinov2_l_upernet_s42"}
COL = {"U-Net R50": "#CC79A7", "DeepLabV3+ R50": "#D55E00", "SegFormer-B2": "#009E73", REF: "#0072B2"}
EP80 = [(REF, f"{REF} (epoch 80)"), ("SegFormer-B2", "SegFormer-B2 (epoch 80)"), ("DeepLabV3+ R50", "DeepLabV3+ R50 (epoch 80)"),
        ("U-Net R50", "U-Net R50 (epoch 80)")]                                                   # names used in results/failure_analysis
W_LABELS = ["1", "2-3", "4-7", "8-15", ">= 16"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "lines.linewidth": 1.4, "savefig.bbox": "tight", "savefig.pad_inches": .02, "pdf.fonttype": 42})
OUT = ROOT / "figures"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig); print("written", name)


def bold_defects(labels):
    for t in labels: t.set_fontweight("bold" if t.get_text() in T7 else "normal")


def fig01_02():
    d = pd.read_csv(RES / "dataset" / "class_distribution_19.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True); y = np.arange(NCL)
    for k, (col, lab, log) in enumerate([("image_share", "images containing the class (%)", False), ("pixel_share", "share of valid pixels (%)", True),
                                         ("mean_image_share_when_present", "mean area when present (% of image)", True)]):
        for j, (sp, alpha) in enumerate([("train", 1.0), ("official val", .45)]):
            s = d[d.split == sp].set_index("class").reindex(CL)
            ax[k].barh(y + (j - .5) * .4, 100 * s[col], height=.38, color=["#0072B2" if c in T7 else "#8C8C8C" for c in CL], alpha=alpha)
        ax[k].set_xlabel(lab); ax[k].grid(axis="y", visible=False)
        if log: ax[k].set_xscale("log")
    ax[0].set_yticks(y); ax[0].set_yticklabels(CL); ax[0].invert_yaxis(); bold_defects(ax[0].get_yticklabels())
    fig.text(.5, -.02, "solid = train (6,935 images), light = official val (975); blue / bold = the 7 defect classes; 640 x 640 masks", ha="center", fontsize=6.5)
    fig.tight_layout(); save(fig, "fig01_dataset_class_distribution")
    r = pd.read_csv(RES / "dataset" / "region_sizes_19.csv"); r = r[r.split == "train"]
    piv = r.pivot(index="class", columns="size_bin", values="share_of_class_regions").reindex(CL)[["< 0.05 %", "0.05-0.5 %", "0.5-5 %", ">= 5 %"]]
    fig, ax = plt.subplots(figsize=(7.2, 3.0)); left = np.zeros(NCL)
    for b, c in zip(piv.columns, ["#08306B", "#2171B5", "#6BAED6", "#C6DBEF"]):
        ax.barh(np.arange(NCL), 100 * piv[b].values, left=left, color=c, label=f"region area {b} of image", height=.75); left += 100 * piv[b].values
    ax.set_yticks(range(NCL)); ax.set_yticklabels(CL); ax.invert_yaxis(); ax.set_xlabel("share of the class's label regions (%), train"); ax.set_xlim(0, 100)
    bold_defects(ax.get_yticklabels()); ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False); save(fig, "fig02_dataset_region_sizes")


def fig03():
    p = {k: v["params_M"] for k, v in json.load(open(RES / "benchmark" / "metrics.json"))["cost"].items()}
    spec = [("U-Net (ResNet-50)", p["U-Net R50"], [("ResNet-50 encoder\nImageNet, 5 stages\n1/2 ... 1/32", "#DCEBF7"),
                                                   ("U-Net decoder\n4 up-blocks with skip\nconnections 1/16 -> 1/1", "#E8F3E2")]),
            ("DeepLabV3+ (ResNet-50)", p["DeepLabV3+ R50"], [("ResNet-50 encoder\nImageNet, output stride 16", "#DCEBF7"),
                                                             ("ASPP\natrous rates 12, 24, 36\n+ image pooling", "#FCE8D2"),
                                                             ("decoder\n1/4 low-level skip\n+ x4 upsampling", "#E8F3E2")]),
            ("SegFormer-B2", p["SegFormer-B2"], [("MiT-B2 encoder\nhierarchical transformer\nImageNet-1k, 4 stages 1/4 ... 1/32", "#DCEBF7"),
                                                 ("all-MLP decoder\nfuse 4 scales at 1/4", "#E8F3E2")]),
            ("DINOv2-L/14 + UPerNet", p[REF], [("DINOv2 ViT-L/14\nself-supervised (LVD-142M)\n24 blocks, 46 x 46 tokens", "#DCEBF7"),
                                               ("4 taps (blocks 6, 12, 18, 24)\nrescaled to 1/4 ... 1/32", "#FCE8D2"), ("UPerNet\nPPM + FPN, 512 ch, 1/4", "#E8F3E2")])]
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 6.4))
    for ax, (title, params, blocks) in zip(axs, spec):
        ax.set_xlim(-1, 101); ax.set_ylim(0, 10); ax.axis("off")

        def box(x, w, t, fc):
            ax.add_patch(FancyBboxPatch((x, 1.5), w, 7, boxstyle="round,pad=0.2,rounding_size=1", fc=fc, ec="#333", lw=.6))
            ax.text(x + w / 2, 5, t, ha="center", va="center", fontsize=6)
        box(0, 11, "image\n640 x 640 x 3", "#F2F2F2"); x = 14; w = (100 - 14 - 17 - 3 * len(blocks)) / len(blocks)
        for t, fc in blocks: ax.annotate("", (x, 5), (x - 2.6, 5), arrowprops=dict(arrowstyle="-|>", lw=.6)); box(x, w, t, fc); x += w + 3
        ax.annotate("", (x, 5), (x - 2.6, 5), arrowprops=dict(arrowstyle="-|>", lw=.6)); box(x, 100 - x, "1 x 1 conv -> 19 logits\nupsample to 640\nsigmoid, threshold 0.5", "#F2F2F2")
        ax.set_title(f"{title}  ({params:.1f} M parameters)", loc="left", fontsize=7.5, pad=1)
    fig.text(.5, .0, "Loss for every model: BCE + soft Dice over valid pixels, 19 independent sigmoids (multi-label). mIoU 7 is read from 7 of the 19 output channels.",
             ha="center", fontsize=6.5)
    fig.tight_layout(); save(fig, "fig03_architectures")


def fig04():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2))
    for m in MODELS:
        h = pd.read_csv(RES / "training_logs" / f"{LOGS[m]}.csv"); miou7 = h[[f"iou_{c}" for c in T7]].mean(axis=1)
        axs[0].plot(h.epoch, 100 * h.miou, color=COL[m], label=m); axs[1].plot(h.epoch, 100 * miou7, color=COL[m]); axs[2].plot(h.epoch, h.val_loss, color=COL[m])
    axs[0].set_ylabel("val mIoU, 19 classes (%)"); axs[1].set_ylabel("val mIoU, 7 defect classes (%)"); axs[2].set_ylabel("val BCE + Dice loss")
    for ax in axs: ax.set_xlabel("epoch")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(); save(fig, "fig04_training_curves")


def fig05_06():
    pc = pd.read_csv(RES / "benchmark" / "per_class.csv"); pc = pc[pc.checkpoint == "epoch 80"]
    fig, ax = plt.subplots(figsize=(7.0, 2.4)); w = .8 / len(MODELS)
    for i, m in enumerate(MODELS):
        v = pc[pc.model == m].set_index("class").loc[CL, "iou"].values
        ax.bar(np.arange(NCL) + (i - (len(MODELS) - 1) / 2) * w, 100 * v, w, color=COL[m], label=m)
    ax.set_xticks(range(NCL)); ax.set_xticklabels(CL, rotation=45, ha="right"); bold_defects(ax.get_xticklabels())
    ax.set_ylabel("IoU (%), official val, epoch 80"); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=.2); save(fig, "fig05_per_class_iou")
    c = pd.read_csv(RES / "benchmark" / "comparison.csv"); c = c[c.checkpoint == "epoch 80"].set_index("model")
    cost = json.load(open(RES / "benchmark" / "metrics.json"))["cost"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, xk, xl in [(axs[0], "gflops_per_img", "GFLOPs per 640 x 640 image"), (axs[1], "bs1_latency_ms_median", "latency, batch 1 (ms)")]:
        for m in MODELS:
            s = 8 + cost[m]["params_M"] / 2
            ax.scatter(cost[m][xk], 100 * c.loc[m, "miou19"], s=s, color=COL[m], label=m, zorder=3)
            ax.scatter(cost[m][xk], 100 * c.loc[m, "miou7"], s=s, facecolor="none", edgecolor=COL[m], zorder=3)
        ax.set_xscale("log"); ax.set_xlabel(xl); ax.set_ylabel("mIoU (%), epoch 80")
    axs[0].legend(frameon=False, fontsize=6, loc="lower right")
    axs[1].text(.02, .97, "filled: mIoU 19 · open: mIoU 7 · size: parameters", transform=axs[1].transAxes, fontsize=5.5, va="top")
    fig.tight_layout(); save(fig, "fig06_computational_efficiency")


def fig07_08():
    size = pd.read_csv(RES / "failure_analysis" / "size_detection.csv")

    def draw(classes, name, ncol):
        nrow = int(np.ceil((len(classes) + 1) / ncol)); fig, axs = plt.subplots(nrow, ncol, figsize=(7.0, 1.8 * nrow), sharey=True); axs = axs.ravel()
        for ax, c in zip(axs, classes):
            for short, full in EP80:
                s = size[(size.model == full) & (size["cls"] == c)]; ok = s.gt_regions.values >= 10                    # bins with >= 10 label regions
                ax.plot(np.arange(4)[ok], 100 * s.detected_tol.values[ok], "o-", ms=3, color=COL[short], label=short)
            n_ = size[(size.model == EP80[0][1]) & (size["cls"] == c)].gt_regions.values
            ax.set_title(c); ax.set_xticks(range(4)); ax.set_ylim(0, 100); ax.set_xlim(-.4, 3.4)
            ax.set_xticklabels([f"{l}\nn={n}" for l, n in zip(["<.05", ".05-.5", ".5-5", "≥5"], n_)], fontsize=5.5)
        for ax in axs[::ncol]: ax.set_ylabel("regions detected (%)")
        for ax in axs[len(classes):]: ax.axis("off")
        ax = axs[len(classes)]; ax.legend(*axs[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=6.5)
        ax.text(.5, .0, "x: region area, % of image (n = label regions)\ndetected: coverage and purity >= 50 % (2-px tol.)\nbins with < 10 regions omitted",
                ha="center", va="bottom", fontsize=5.5, transform=ax.transAxes)
        fig.tight_layout(); save(fig, name)
    draw(T7, "fig07_defect_size_detection_7classes", 4); draw(CL, "fig08_defect_size_detection_19classes", 5)


def fig09():
    width = pd.read_csv(RES / "failure_analysis" / "crack_width_centreline.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3)); x = np.arange(len(W_LABELS))
    w0 = width[width.model == EP80[0][1]]; axs[0].bar(x, 100 * w0.gt_centreline_px / w0.gt_centreline_px.sum(), color="#8C8C8C")
    axs[0].set_ylabel("label crack centre line (%)"); axs[0].set_title("label crack width distribution")
    for short, full in EP80:
        s = width[width.model == full]; axs[1].plot(x, 100 * s.recall_2px, "o-", ms=3, color=COL[short], label=short)
        axs[2].plot(x, 100 * s.precision_2px, "o-", ms=3, color=COL[short])
    axs[1].set_ylabel("centre-line recall (%)"); axs[1].set_title("recall vs label width")
    axs[2].set_ylabel("centre-line precision (%)"); axs[2].set_title("precision vs predicted width")
    for ax in axs: ax.set_xticks(x); ax.set_xticklabels(W_LABELS); ax.set_xlabel("local crack width (px, 640 grid)")
    for ax in axs[1:]: ax.set_ylim(0, 100)
    axs[0].grid(axis="x", visible=False)
    fig.legend(*axs[1].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(); save(fig, "fig09_crack_width")


def fig10():
    thr = pd.read_csv(RES / "failure_analysis" / "threshold_per_class.csv"); s = thr[thr.model == EP80[0][1]].set_index("class").loc[CL]
    fig, ax = plt.subplots(figsize=(7.0, 2.4)); xx = np.arange(NCL); w = .38
    ax.bar(xx - w / 2, 100 * s["precision_at_0.5"], w, color="#0072B2", label="precision"); ax.bar(xx + w / 2, 100 * s["recall_at_0.5"], w, color="#E69F00", label="recall")
    ax.set_xticks(xx); ax.set_xticklabels(CL, rotation=45, ha="right"); bold_defects(ax.get_xticklabels())
    ax.set_ylabel(f"%, threshold 0.5\n{REF}, epoch 80"); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=2, fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=.2); save(fig, "fig10_precision_recall_per_class")


def fig12():
    d = pd.read_csv(RES / "inference_resolution" / "per_condition.csv"); fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3))
    for k, (col, lab) in enumerate([("miou19", "mIoU 19 (%)"), ("miou7", "mIoU 7 (%)"), ("iou_Crack", "Crack IoU (%)"), ("thin_crack_recall_2px", "thin-crack recall (%)")]):
        for g, ls in [(640, "-"), (1280, "--")]:
            s = d[d.grid == g]
            ax[k].plot(range(len(s)), 100 * s[col], "o" + ls, ms=3, lw=1, color="#0072B2", label=f"{g} x {g} ground truth" if k == 0 else None)
        ax[k].set_xticks(range(len(s))); ax[k].set_xticklabels(list(s.condition), rotation=40, ha="right", fontsize=6); ax[k].set_title(lab)
    fig.legend(loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(.5, 1.1), frameon=False); fig.tight_layout(); save(fig, "fig12_inference_resolution_tiles")


def fig13():
    d = pd.read_csv(RES / "tta_thresholds" / "summary.csv"); fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for ax, cls in zip(axs, ["19 classes", "7 defect classes"]):
        s = d[d.classes == cls]; ms = list(dict.fromkeys(s.model)); x = np.arange(len(ms)); w = .2
        for j, (col, lab, c) in enumerate([("miou_at_0.5", "threshold 0.5", "#8C8C8C"), ("miou_crossfit_global_tau", "one global tau (cross-fitted)", "#56B4E9"),
                                           ("miou_crossfit_per_class_tau", "per-class tau (cross-fitted)", "#0072B2")]):
            for k, (tta, hatch) in enumerate([("none", None), ("hflip", "////")]):
                v = [100 * s[(s.model == m) & (s.tta == tta)][col].iloc[0] for m in ms]
                ax.bar(x + (j - 1) * w + (k - .5) * w / 2, v, w / 2, color=c, hatch=hatch, edgecolor="white", lw=.3,
                       label=f"{lab}{', flip TTA' if tta == 'hflip' else ''}" if cls == "19 classes" else None)
        short = [m.replace("DINOv2-L/14 + UPerNet", "DINOv2").replace(" R50", "").replace(" (", "\n(").replace("best epoch 71", "best ep. 71") for m in ms]
        ax.set_xticks(x); ax.set_xticklabels(short, fontsize=6); ax.set_ylabel(f"mIoU, {cls} (%)")
        lo = min(100 * s[["miou_at_0.5", "miou_crossfit_per_class_tau"]].min()); ax.set_ylim(lo - 3, None); ax.grid(axis="x", visible=False)
    fig.legend(loc="upper center", ncol=3, fontsize=5.8, bbox_to_anchor=(.5, 1.12), frameon=False); fig.tight_layout(); save(fig, "fig13_inference_tta_thresholds")


def fig14():
    """Cropping study: crops minus matched baseline with paired-bootstrap 95 % CIs; orange ticks = tolerance of the predefined decision rule."""
    d = json.load(open(RES / "cropping_study" / "decision_phase1.json", encoding="utf-8"))["differences_crops_minus_baseline"]
    BLUE, ORANGE, INK = "#1f4e79", "#c0580a", "#1b1b1b"
    rows = [("mIoU$_{19}$", d["d_miou19"], d["ci19_lo"], d["ci19_hi"], -0.5), ("mIoU$_{7}$", d["d_miou7"], d["ci7_lo"], d["ci7_hi"], -0.5),
            ("Crack IoU", d["d_crack_iou"], d["crack_ci_lo"], d["crack_ci_hi"], -1.0),
            ("Small regions\ndetected", d["d_small_regions_detected"], d["small_ci_lo"], d["small_ci_hi"], None),
            ("Thin-crack\nrecall", d["d_thin_crack_recall"], None, None, None)]
    fig, ax = plt.subplots(figsize=(6.4, 2.5)); n = len(rows); ax.axvline(0, color=INK, lw=0.8, zorder=1)
    for i, (lab, v, lo, hi, tol) in enumerate(rows):
        y = n - 1 - i; v *= 100
        if tol is not None: ax.plot([tol, tol], [y - 0.3, y + 0.3], color=ORANGE, lw=1.8, zorder=2)
        if lo is not None:
            ax.plot([lo * 100, hi * 100], [y, y], color=BLUE, lw=1.6, solid_capstyle="butt", zorder=2); ax.plot([v], [y], "o", color=BLUE, ms=5.5, zorder=3)
            ax.text(max(hi * 100, v) + 0.25, y, f"{v:+.2f}  [{lo * 100:+.2f}, {hi * 100:+.2f}]".replace("-", "−"), va="center", fontsize=7.4)
        else:
            ax.plot([v], [y], "o", mfc="white", mec=BLUE, mew=1.4, ms=5.5, zorder=3); ax.text(v + 0.25, y, f"{v:+.2f}  (no CI computed)", va="center", fontsize=7.4)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1]); ax.set_xlim(-4.2, 9.2); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("crops minus matched baseline (percentage points)"); ax.grid(axis="y", visible=False)
    for s in ("left",): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.plot([], [], color=ORANGE, lw=1.8, label="tolerance of the decision rule")
    ax.legend(loc="upper right", frameon=False, fontsize=7); fig.tight_layout(); save(fig, "fig14_cropping_study")


def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "figures")); a = ap.parse_args()
    OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig01_02, fig03, fig04, fig05_06, fig07_08, fig09, fig10, fig12, fig13, fig14): f()


if __name__ == "__main__":
    main()
