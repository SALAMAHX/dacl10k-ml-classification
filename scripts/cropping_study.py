"""Cropping study report and its pre-registered decision rule (official validation split, threshold 0.5, final epoch, seed 42).

  python scripts/cropping_study.py [--out results/cropping_study]

Rows: the shared starting checkpoint (DINOv2-L/14 + UPerNet, epoch 80; reference only), the matched baseline (+10 epochs), the defect-aware
crops (+10 epochs) and, if it exists, the random-crop control. Per run: mIoU 19 / 7, per-class IoU / precision / recall / F1, crack clDice,
thin-crack centre-line recall (<= 3 px, 2-px tolerance) and detection of small label regions (< 0.05 % of the image, 7 defect classes,
2-px tolerance). Differences to the baseline with paired image bootstrap CIs (1,000 resamples).

Decision rule (fixed on 4 Dec 2026 before any result; crops minus matched baseline):
  improvement  = any of (a) mIoU 19 gain with CI lower bound > 0; (b) small-region detection gain >= +2.0 points with CI lower bound > 0;
                        (c) thin-crack recall gain >= +2.0 points
  no unacceptable degradation = change in mIoU 19 >= -0.5 points, in mIoU 7 >= -0.5 points, in Crack IoU >= -1.0 point
  PASS = improvement and no unacceptable degradation  ->  run seeds 43 / 44 and the random-crop control;  FAIL -> stop."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch
from src import data as D
from src.evaluation import checkpoints, infer, load_entry
from src.metrics import scores, bootstrap, SIZE_EDGES

ARMS = [("dinov2_ep80", "starting checkpoint (epoch 80)"), ("crop_baseline", "matched baseline"), ("crop_defect", "defect-aware crops"),
        ("crop_random", "random crops (control)")]
RULE = {"min_gain_small": 0.02, "min_gain_thin": 0.02, "min_d_miou19": -0.005, "min_d_miou7": -0.005, "min_d_crack": -0.01}


def boot_small(sa, sb, N, n=1000, seed=0):
    """paired image bootstrap of the difference in small-region detection rate (b - a); the label regions are the same in a and b"""
    na = np.bincount(sa["name"], minlength=N).astype(float); da = np.bincount(sa["name"], weights=sa.detected_tol.astype(float), minlength=N)
    db = np.bincount(sb["name"], weights=sb.detected_tol.astype(float), minlength=N); g = np.random.default_rng(seed); d = []
    for _ in range(n): ix = g.integers(0, N, N); d.append((db[ix].sum() - da[ix].sum()) / max(na[ix].sum(), 1))
    return np.percentile(d, [2.5, 97.5])


def diff(b, d, cb, cd, sb, sd, N):
    (lo, hi), (clo, chi) = bootstrap(cb, cd); (lo7, hi7), _ = bootstrap(cb[:, D.DIDX], cd[:, D.DIDX]); slo, shi = boot_small(sb, sd, N)
    return {"d_miou19": d["miou19"] - b["miou19"], "ci19_lo": lo, "ci19_hi": hi, "d_miou7": d["miou7"] - b["miou7"], "ci7_lo": lo7, "ci7_hi": hi7,
            "d_crack_iou": d["iou_Crack"] - b["iou_Crack"], "crack_ci_lo": clo, "crack_ci_hi": chi,
            "d_small_regions_detected": d["small_regions_detected_tol"] - b["small_regions_detected_tol"], "small_ci_lo": slo, "small_ci_hi": shi,
            "d_thin_crack_recall": d["thin_crack_recall_2px"] - b["thin_crack_recall_2px"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int); ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "results" / "cropping_study")); ap.add_argument("--checkpoints", default=str(ROOT / "configs" / "checkpoints.yaml"), help="checkpoint list (YAML)"); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    img, msk, _ = D.load("validation", n=a.n); N = len(img); ck = checkpoints([k for k, _ in ARMS], a.checkpoints); rows, cnt, small = {}, {}, {}
    for k, arm in ARMS:
        if k not in ck or not ck[k]["path"].exists(): print(f"skip {arm}: no checkpoint", flush=True); continue
        net, ep = load_entry(ck[k], a.device); r = infer(net, img, msk, dev=a.device, topo=True); del net; torch.cuda.empty_cache()
        iou, P, R, F1 = scores(r["cnt"]); reg = pd.DataFrame(r["cm"].rows, columns=r["cm"].COLS)
        sm = reg[(reg.area_frac < SIZE_EDGES[1]) & reg.c.isin(D.DIDX)][["name", "detected_tol"]].assign(name=lambda d: d["name"].astype(int))
        rows[k] = {"arm": arm, "epoch": ep, "miou19": iou.mean(), "miou7": iou[D.DIDX].mean(), **{f"{m}_{c}": v[j] for m, v in (("iou", iou), ("precision", P), ("recall", R), ("f1", F1))
                                                                                                 for j, c in enumerate(D.CLASSES)},
                   "crack_cldice": r["topo"].result()["cldice"], "thin_crack_recall_2px": r["width"].thin_recall(),
                   "small_regions_detected_tol": float(sm.detected_tol.mean()) if len(sm) else np.nan}
        cnt[k], small[k] = r["cnt"], sm; print(f"{arm} (epoch {ep}): mIoU19 {iou.mean():.4f} mIoU7 {iou[D.DIDX].mean():.4f}", flush=True)
    pd.DataFrame(rows.values()).round(5).to_csv(out / "per_run.csv", index=False)
    comps = [(x, "crop_baseline") for x in ("crop_defect", "crop_random")] + [("crop_defect", "crop_random")]
    dd = {f"{x} minus {y}": diff(rows[y], rows[x], cnt[y], cnt[x], small[y], small[x], N) for x, y in comps if x in rows and y in rows}
    pd.DataFrame([{"comparison": c, **v} for c, v in dd.items()]).round(5).to_csv(out / "differences.csv", index=False)
    if "crop_defect minus crop_baseline" in dd:
        b = dd["crop_defect minus crop_baseline"]
        imp = {"a_miou19_ci_above_0": bool(b["ci19_lo"] > 0), "b_small_regions": bool(b["d_small_regions_detected"] >= RULE["min_gain_small"] and b["small_ci_lo"] > 0),
               "c_thin_crack_recall": bool(b["d_thin_crack_recall"] >= RULE["min_gain_thin"])}
        deg = {"miou19_ok": bool(b["d_miou19"] >= RULE["min_d_miou19"]), "miou7_ok": bool(b["d_miou7"] >= RULE["min_d_miou7"]), "crack_ok": bool(b["d_crack_iou"] >= RULE["min_d_crack"])}
        dec = "PASS" if any(imp.values()) and all(deg.values()) else "FAIL"
        json.dump({"decision": dec, "improvement": imp, "no_degradation": deg, "rule": RULE, "differences_crops_minus_baseline": {k: float(v) for k, v in b.items()}},
                  open(out / "decision.json", "w"), indent=1); print("decision (pre-registered rule):", dec)
    print("written", out)


if __name__ == "__main__":
    main()
