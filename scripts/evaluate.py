"""Evaluate checkpoints on the official validation split (975 images, 640 x 640, threshold 0.5): the architecture benchmark.

  python scripts/evaluate.py                                   # all eight benchmark checkpoints of configs/checkpoints.yaml
  python scripts/evaluate.py --keys dinov2_ep80 --cost         # one checkpoint, plus parameters / GFLOPs / latency / throughput

Writes to --out (default results/benchmark): comparison.csv (mIoU 19, mIoU 7 = mean of the 7 defect classes of the same 19-class
output, mean precision / recall / F1, per-class IoU, Crack clDice), per_class.csv (IoU / precision / recall / F1) and bootstrap.csv:
paired image bootstrap (1,000 resamples) of every model minus the reference at the same checkpoint type (best epoch / epoch 80).
All numbers are validation results; the best-epoch checkpoints were selected on this split."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch
from src import data as D, models as M
from src.evaluation import checkpoints, infer, load_entry
from src.metrics import scores, bootstrap

BENCHMARK = ["unet_best", "unet_ep80", "deeplab_best", "deeplab_ep80", "segformer_best", "segformer_ep80", "dinov2_best", "dinov2_ep80"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keys", default=",".join(BENCHMARK)); ap.add_argument("--reference", default="dinov2")
    ap.add_argument("--out", default=str(ROOT / "results" / "benchmark")); ap.add_argument("--n", type=int, help="first n images (tests)")
    ap.add_argument("--cost", action="store_true"); ap.add_argument("--device", default="cuda"); ap.add_argument("--checkpoints", default=str(ROOT / "configs" / "checkpoints.yaml"), help="checkpoint list (YAML)"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    img, msk, _ = D.load("validation", n=a.n); res, rows, pcs, boots = {}, [], [], []
    for k, e in checkpoints(a.keys.split(","), a.checkpoints).items():
        if not e["path"].exists(): print(f"skip {k}: {e['path']} not found", flush=True); continue
        net, ep = load_entry(e, a.device); r = infer(net, img, msk, dev=a.device, topo=True); res[k] = r["cnt"]
        iou, P, R, F1 = scores(r["cnt"]); t = r["topo"].result()
        row = {"key": k, "model": e["label"], "epoch": ep, "miou19": iou.mean(), "miou7": iou[D.DIDX].mean(), "mean_precision19": P.mean(), "mean_recall19": R.mean(),
               "mean_f1_19": F1.mean(), "mean_precision7": P[D.DIDX].mean(), "mean_recall7": R[D.DIDX].mean(), "mean_f1_7": F1[D.DIDX].mean(),
               **{f"iou_{c}": iou[j] for j, c in enumerate(D.CLASSES)}, "crack_cldice": t["cldice"], "crack_fragments_per_detected": t["fragments_per_detected_crack_mean"]}
        if a.cost: row.update(M.cost(net, dev=a.device))
        log = e["path"].parent.parent / "metrics.csv"
        if log.exists(): row["train_hours"] = pd.read_csv(log).epoch_s.sum() / 3600
        rows.append(row); pcs += [{"key": k, "model": e["label"], "class": c, "defect_class_7": c in D.DEFECTS, "iou": iou[j], "precision": P[j], "recall": R[j], "f1": F1[j]}
                                  for j, c in enumerate(D.CLASSES)]
        print(f"{e['label']} (epoch {ep}): mIoU19 {iou.mean():.4f} mIoU7 {iou[D.DIDX].mean():.4f}", flush=True); del net; torch.cuda.empty_cache()
    for k in res:
        model, which = k.rsplit("_", 1); ref = f"{a.reference}_{which}"
        if model == a.reference or ref not in res: continue
        A_, B_ = res[ref], res[k]; (lo, hi), (clo, chi) = bootstrap(A_, B_); (lo7, hi7), _ = bootstrap(A_[:, D.DIDX], B_[:, D.DIDX]); ia, ib = scores(A_)[0], scores(B_)[0]
        boots.append({"key": k, "reference": ref, "d_miou19": ib.mean() - ia.mean(), "ci19_lo": lo, "ci19_hi": hi, "d_miou7": ib[D.DIDX].mean() - ia[D.DIDX].mean(),
                      "ci7_lo": lo7, "ci7_hi": hi7, "d_crack_iou": ib[0] - ia[0], "crack_ci_lo": clo, "crack_ci_hi": chi})
    pd.DataFrame(rows).round(5).to_csv(out / "comparison.csv", index=False); pd.DataFrame(pcs).round(5).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(boots).round(5).to_csv(out / "bootstrap.csv", index=False); print("written", out)


if __name__ == "__main__":
    main()
