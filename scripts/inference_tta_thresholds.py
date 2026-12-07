"""Inference-only test: horizontal-flip test-time augmentation and class-specific thresholds (negative result; also the published
inference conditions used in the comparison with Khan & Kromanis 2026).

  python scripts/inference_tta_thresholds.py                                        # benchmark checkpoints -> results/tta_thresholds
  python scripts/inference_tta_thresholds.py --keys crop_baseline,crop_defect --out results/cropping_study/tta_thresholds

Conditions: single pass vs flip TTA (mean of the probabilities of the image and its mirror). Thresholds: 0.5; per-class tau tuned on the full
split (optimistic upper bound); per-class and one global tau cross-fitted (tuned on a random half, scored on the other, 20 splits).
Scored on all 19 classes and on the 7 defect classes of the same output. Paired image bootstrap of flip TTA minus single pass at 0.5."""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch
from src import data as D
from src.evaluation import checkpoints, histograms, load_entry
from src.metrics import thresholds, counts05, bootstrap, scores, NB


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keys", default="dinov2_best,dinov2_ep80,segformer_ep80,unet_ep80,deeplab_ep80")
    ap.add_argument("--n", type=int); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", default=str(ROOT / "results" / "tta_thresholds"))
    ap.add_argument("--checkpoints", default=str(ROOT / "configs" / "checkpoints.yaml"), help="checkpoint list (YAML)"); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    img, msk, _ = D.load("validation", n=a.n); summ, per, boots = [], [], []
    for k, e in checkpoints(a.keys.split(","), a.checkpoints).items():
        if not e["path"].exists(): print(f"skip {k}: {e['path']} not found", flush=True); continue
        net, ep = load_entry(e, a.device); H = {f: histograms(net, img, msk, a.device, f) for f in (False, True)}; del net; torch.cuda.empty_cache(); name = e["label"]
        for sname, idx, cls in [("19 classes", list(range(D.NC)), D.CLASSES), ("7 defect classes", D.DIDX, D.DEFECTS)]:
            for f in (False, True):
                th = thresholds(H[f][:, idx]); tta = "hflip" if f else "none"
                summ.append({"model": name, "epoch": ep, "classes": sname, "tta": tta, "miou_at_0.5": th["iou05"].mean(), "miou_oracle_per_class_tau": th["oracle"].mean(),
                             "miou_crossfit_per_class_tau": th["cf_cls"].mean(1).mean(), "miou_crossfit_per_class_tau_sd": th["cf_cls"].mean(1).std(),
                             "miou_crossfit_global_tau": th["cf_glob"].mean(1).mean(), "oracle_global_tau": th["k_glob"] / NB})
                per += [{"model": name, "classes": sname, "tta": tta, "class": c, "iou_at_0.5": th["iou05"][j], "precision_at_0.5": th["P05"][j],
                         "recall_at_0.5": th["R05"][j], "oracle_tau": th["k_cls"][j] / NB, "iou_oracle_tau": th["oracle"][j],
                         "iou_crossfit_tau": th["cf_cls"][:, j].mean()} for j, c in enumerate(cls)]
            ca, cb = counts05(H[False][:, idx]), counts05(H[True][:, idx]); (lo, hi), _ = bootstrap(ca, cb)
            boots.append({"model": name, "classes": sname, "comparison": "hflip TTA minus none, threshold 0.5",
                          "d_miou": scores(cb)[0].mean() - scores(ca)[0].mean(), "ci_lo": lo, "ci_hi": hi})
        print(name, "done", flush=True)
    pd.DataFrame(summ).round(5).to_csv(out / "summary.csv", index=False); pd.DataFrame(per).round(5).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(boots).round(5).to_csv(out / "bootstrap_tta.csv", index=False); print("written", out)


if __name__ == "__main__":
    main()
