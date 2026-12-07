"""Qualitative successes and failures (fig11): official validation split, 640 grid, threshold 0.5, the four epoch-80 checkpoints.

  python scripts/qualitative.py                 # redraw the figure for the images listed in results/qualitative/qualitative_selection.csv
  python scripts/qualitative.py --reselect      # score all 975 images and apply the selection rule again (rewrites both CSVs)

Needs the 640 cache (scripts/prepare_data.py) and the checkpoints of configs/checkpoints.yaml (pass --checkpoints for another list).
The images are chosen by a fixed rule on the DINOv2 scores, not by hand:
  per-image IoU of every defect class with >= 500 labelled pixels; image score = mean over those classes;
  eligible = >= 1 such class and >= 3 % of the image labelled with a defect class;
  successes = the 3 eligible images with the highest score; failures = the 3 with the lowest score;
  thin-crack failure = among images whose Crack label has >= 500 px and a median label width <= 3 px (distance transform),
  the one with the lowest Crack IoU. An image is used once (next in rank otherwise)."""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src import data as D
from src.evaluation import checkpoints, load_entry

KEYS = ["dinov2_ep80", "segformer_ep80", "deeplab_ep80", "unet_ep80"]
SHORT = {"dinov2_ep80": "DINOv2-L/14 + UPerNet", "segformer_ep80": "SegFormer-B2", "deeplab_ep80": "DeepLabV3+ R50", "unet_ep80": "U-Net R50"}
COLOR = {"Crack": "#0072B2", "ACrack": "#56B4E9", "Efflorescence": "#009E73", "Rust": "#D55E00", "Cavity": "#CC79A7", "Spalling": "#E69F00",
         "ExposedRebars": "#F0E442"}
RGB = np.array([matplotlib.colors.to_rgb(COLOR[c]) for c in D.DEFECTS])
OUT = ROOT / "results" / "qualitative"


@torch.no_grad()
def masks(net, img_u8, dev):
    """uint8 (B,640,640,3) -> bool (B,7,640,640) for the 7 defect channels at threshold 0.5"""
    x = D.prep(img_u8.to(dev)).contiguous(memory_format=torch.channels_last)
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        p = torch.sigmoid(net(x).float())
    return (p[:, D.DIDX] >= .5).cpu().numpy()


def overlay(im, m):
    o = im.astype(np.float32) / 255
    for c in np.argsort([-x.sum() for x in m]): o[m[c]] = 0.45 * o[m[c]] + 0.55 * RGB[c]
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reselect", action="store_true"); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--checkpoints", default=str(ROOT / "configs" / "checkpoints.yaml")); ap.add_argument("--out", default=str(ROOT / "figures")); a = ap.parse_args()
    img, msk, names = D.load("validation")
    sel_file = OUT / "qualitative_selection.csv"
    idx = list(range(len(names))) if a.reselect else [names.index(n) for n in pd.read_csv(sel_file).image]
    y = np.stack([(D.unpack(msk[i:i + 1])[0][0, D.DIDX] > .5).numpy() for i in idx])
    preds, rows = {}, []
    for k, e in checkpoints(KEYS, a.checkpoints).items():
        net, _ = load_entry(e, a.device); P = np.zeros((len(idx), 7, 640, 640), bool)
        for s in range(0, len(idx), 8): P[s:s + 8] = masks(net, img[idx[s:s + 8]], a.device)
        preds[k] = P; del net; torch.cuda.empty_cache() if a.device == "cuda" else None
        for j, i in enumerate(idx):
            for c in range(7):
                g, p = y[j, c], P[j, c]; gp = int(g.sum())
                rows.append({"image": names[i], "model": SHORT[k], "class": D.DEFECTS[c], "gt_px": gp, "pred_px": int(p.sum()),
                             "iou": (g & p).sum() / max((g | p).sum(), 1) if gp >= 500 else np.nan})
    df = pd.DataFrame(rows); sel_names = [names[i] for i in idx]
    if a.reselect:
        df.round(4).to_csv(OUT / "qualitative_per_image.csv", index=False)
        d = df[df.model == SHORT[KEYS[0]]]; cov = y.any(1).mean((1, 2)); sc = d.groupby("image").iou.mean()
        ok = [n for j, n in enumerate(sel_names) if cov[j] >= .03 and sc.get(n) == sc.get(n)]; ranked = sc[ok].sort_values(); sel, used = [], set()
        for role, seq in [("success", list(ranked.index[::-1])), ("failure", list(ranked.index))]:
            k = 0
            for n in seq:
                if k == 3: break
                if n not in used: sel.append((role, n)); used.add(n); k += 1
        thin = []
        for j, n in enumerate(sel_names):
            g = y[j, 0]
            if g.sum() >= 500:
                dt = cv2.distanceTransform(g.astype(np.uint8), cv2.DIST_L2, 3)
                if 2 * np.median(dt[g]) <= 3: thin.append((d[(d.image == n) & (d["class"] == "Crack")].iou.iloc[0], n))
        for ci, n in sorted(thin):
            if n not in used: sel.append(("thin-crack failure", n)); used.add(n); break
        S = pd.DataFrame([{"role": r, "image": n, "score_dinov2": sc.get(n), "labelled_share": cov[sel_names.index(n)],
                           **{f"miou_present_{SHORT[k]}": df[(df.model == SHORT[k]) & (df.image == n)].iou.mean() for k in KEYS}} for r, n in sel])
        S.round(4).to_csv(sel_file, index=False)
    else:
        S = pd.read_csv(sel_file)
        for _, r in S.iterrows():                                     # the recomputed scores must match the stored ones
            for k in KEYS:
                v = df[(df.model == SHORT[k]) & (df.image == r.image)].iou.mean()
                assert abs(v - r[f"miou_present_{SHORT[k]}"]) < 2e-3, (r.image, k, v, r[f"miou_present_{SHORT[k]}"])
        print("per-image scores match results/qualitative/qualitative_selection.csv")
    R, K = len(S), 2 + len(KEYS); f, ax = plt.subplots(R, K, figsize=(3 * K, 3 * R), squeeze=False)
    for r, row in enumerate(S.itertuples()):
        j = sel_names.index(row.image); im = img[idx[j]].numpy()
        panels = [(im / 255, f"{row.role}\n{row.image}"), (overlay(im, y[j]), "ground truth")]
        panels += [(overlay(im, preds[k][j]), f"{SHORT[k]}\nmean IoU (present) {100 * S.iloc[r][f'miou_present_{SHORT[k]}']:.1f} %") for k in KEYS]
        for c, (p, t) in enumerate(panels):
            ax[r, c].imshow(p[::2, ::2]); ax[r, c].set_title(t, fontsize=9); ax[r, c].axis("off")             # 320 px per panel
    f.legend(handles=[Patch(color=COLOR[c], label=c) for c in D.DEFECTS], loc="upper center", ncol=7, bbox_to_anchor=(.5, 1.0 + .25 / R), fontsize=11)
    f.tight_layout(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f.savefig(out / "fig11_qualitative_predictions.jpg", dpi=110, bbox_inches="tight", pil_kwargs={"quality": 88})   # photos: JPEG keeps the file small
    print("written", out / "fig11_qualitative_predictions.jpg")


if __name__ == "__main__":
    main()
