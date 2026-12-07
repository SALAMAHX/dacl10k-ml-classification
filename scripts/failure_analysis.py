"""Failure analysis of the benchmark checkpoints (official validation split, 640 x 640, all 19 output channels, threshold 0.5).

  python scripts/failure_analysis.py [--keys dinov2_ep80,segformer_ep80] [--out results/failure_analysis]

 1. size       detection of every label region by its area (share of the image): coverage and purity >= 50 %, 2-px tolerance
               (src/metrics.py ComponentMetrics), and false-positive regions per 100 images                      -> size_detection.csv
 2. width      Crack centre-line recall / precision by local width in px of the 640 grid, and label cracks detected by median width
                                                                                  -> crack_width_centreline.csv, crack_width_components.csv
 3. threshold  IoU / precision / recall / F1 at every threshold 0.01-0.99; per-class thresholds tuned on the full split (optimistic)
               and cross-fitted (tuned on one half of the images, scored on the other, 20 splits)
                                                         -> threshold_summary.csv, threshold_per_class.csv, threshold_curves.csv
 4. errors     share of label pixels missed, of predicted pixels wrong, and which class (or none) the missed pixels were predicted as
                                                                                                          -> errors_per_class.csv"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch
from src import data as D
from src.evaluation import checkpoints, infer, load_entry
from src.metrics import thresholds, iou_of, W_EDGES, W_LABELS, NB

CL, T7, TIDX = D.CLASSES, D.DEFECTS, D.DIDX
KEYS = "dinov2_best,dinov2_ep80,segformer_best,segformer_ep80,unet_best,unet_ep80,deeplab_best,deeplab_ep80"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keys", default=KEYS); ap.add_argument("--n", type=int); ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "results" / "failure_analysis")); ap.add_argument("--checkpoints", default=str(ROOT / "configs" / "checkpoints.yaml"), help="checkpoint list (YAML)"); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    img, msk, _ = D.load("validation", n=a.n); N = len(img)
    size_rows, width_rows, comp_rows, thr_rows, curve_rows, summ, err_rows = [], [], [], [], [], [], []
    for k, e in checkpoints(a.keys.split(","), a.checkpoints).items():
        if not e["path"].exists(): print(f"skip {k}: {e['path']} not found", flush=True); continue
        net, ep = load_entry(e, a.device); r = infer(net, img, msk, dev=a.device); del net; torch.cuda.empty_cache(); name = e["label"]
        cnt, hist, cm, wd, conf = r["cnt"], r["hist"], r["cm"], r["width"], r["conf"]
        tp, fp, fn = cnt[..., 0].sum(0), cnt[..., 1].sum(0), cnt[..., 2].sum(0); iou5 = iou_of(tp, fp, fn)
        th = thresholds(hist); htp, hfp, hfn = th["curves"]; hiou = iou_of(htp, hfp, hfn); r19 = np.arange(D.NC)
        print(f"{name} (epoch {ep}): mIoU19 {iou5.mean():.4f} mIoU7 {iou5[TIDX].mean():.4f}; cross-fitted tau {th['cf_cls'].mean(1).mean():.4f}", flush=True)
        t_ = cm.size_table(CL, N); t_["defect_class_7"] = t_["cls"].isin(T7); t_.insert(0, "model", name); size_rows.append(t_)
        for j, lab in enumerate(W_LABELS):
            width_rows.append({"model": name, "width_px": lab, "gt_centreline_px": int(wd.gt_n[j]), "recall_strict": wd.gt_hit[j] / max(wd.gt_n[j], 1),
                               "recall_2px": wd.gt_hit_tol[j] / max(wd.gt_n[j], 1), "pred_centreline_px": int(wd.pr_n[j]), "precision_2px": wd.pr_ok[j] / max(wd.pr_n[j], 1)})
        cw = pd.DataFrame(wd.comp, columns=["median_width_px", "centreline_px", "centreline_recall_2px"]); cw["bin"] = pd.cut(cw.median_width_px, W_EDGES, labels=W_LABELS, right=False)
        cw = cw.groupby("bin", observed=False).agg(label_cracks=("centreline_px", "size"), detected=("centreline_recall_2px", lambda s: (s >= .5).mean()),
                                                     mean_centreline_recall=("centreline_recall_2px", "mean")).reset_index().rename(columns={"bin": "median_width_px"})
        cw.insert(0, "model", name); comp_rows.append(cw)
        P_ = htp / np.maximum(htp + hfp, 1); R_ = htp / np.maximum(htp + hfn, 1); F_ = 2 * htp / np.maximum(2 * htp + hfp + hfn, 1)
        for j, c in enumerate(CL):
            kc = th["k_cls"][j]
            thr_rows.append({"model": name, "class": c, "defect_class_7": c in T7, "iou_at_0.5": iou5[j], "precision_at_0.5": P_[j, NB // 2], "recall_at_0.5": R_[j, NB // 2],
                             "f1_at_0.5": F_[j, NB // 2], "oracle_tau": kc / NB, "oracle_iou": hiou[j, kc], "crossfit_iou_mean": th["cf_cls"][:, j].mean(),
                             "crossfit_iou_sd": th["cf_cls"][:, j].std(), "tuned_tau_min": th["tau_min"][j], "tuned_tau_max": th["tau_max"][j]})
            curve_rows += [{"model": name, "class": c, "tau": q / NB, "iou": hiou[j, q], "precision": P_[j, q], "recall": R_[j, q], "f1": F_[j, q]} for q in range(1, NB)]
        cf, cg = th["cf_cls"], th["cf_glob"]
        summ.append({"model": name, "epoch": ep, "miou19_at_0.5": iou5.mean(), "miou7_at_0.5": iou5[TIDX].mean(),
                     "miou19_oracle_per_class_tau": hiou[r19, th["k_cls"]].mean(), "miou7_oracle_per_class_tau": hiou[r19, th["k_cls"]][TIDX].mean(),
                     "miou19_crossfit_per_class_tau": cf.mean(1).mean(), "miou19_crossfit_per_class_tau_sd": cf.mean(1).std(),
                     "miou7_crossfit_per_class_tau": cf[:, TIDX].mean(1).mean(), "miou7_crossfit_per_class_tau_sd": cf[:, TIDX].mean(1).std(),
                     "oracle_global_tau": th["k_glob"] / NB, "miou19_crossfit_global_tau": cg.mean(1).mean(), "miou7_crossfit_global_tau": cg[:, TIDX].mean(1).mean(),
                     "mean_precision19_at_0.5": P_[:, NB // 2].mean(), "mean_recall19_at_0.5": R_[:, NB // 2].mean(),
                     "mean_precision7_at_0.5": P_[TIDX, NB // 2].mean(), "mean_recall7_at_0.5": R_[TIDX, NB // 2].mean()})
        for j, c in enumerate(CL):
            lab_px = tp[j] + fn[j]; top = [(CL[b], conf[j, b] / max(lab_px, 1)) for b in np.argsort(-conf[j, :D.NC]) if b != j][:3]
            err_rows.append({"model": name, "class": c, "defect_class_7": c in T7, "label_px": int(lab_px), "pred_px": int(tp[j] + fp[j]),
                             "missed_share": fn[j] / max(lab_px, 1), "false_share_of_pred": fp[j] / max(tp[j] + fp[j], 1),
                             "missed_as_no_class_share_of_missed": conf[j, D.NC] / max(fn[j], 1),
                             **{f"missed_as_{q + 1}": f"{n_} ({100 * s_:.1f} %)" for q, (n_, s_) in enumerate(top)}})
    for df, f in [(pd.concat(size_rows), "size_detection"), (pd.DataFrame(width_rows), "crack_width_centreline"), (pd.concat(comp_rows), "crack_width_components"),
                  (pd.DataFrame(thr_rows), "threshold_per_class"), (pd.DataFrame(curve_rows), "threshold_curves"), (pd.DataFrame(summ), "threshold_summary"),
                  (pd.DataFrame(err_rows), "errors_per_class")]:
        df.round(4).to_csv(out / f"{f}.csv", index=False)
    print("written", out)


if __name__ == "__main__":
    main()
