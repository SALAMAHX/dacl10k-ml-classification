"""Rebuild results/experiment_registry.csv from the saved artifacts (read-only on everything else).

One row per segmentation experiment. Every value is read from a file that already exists
(configs/, results/metrics/, results/logs/, results/yolo/, the checkpoint manifest); nothing is
typed in by hand. The 'provenance' column names the files each row came from.

    python scripts/build_registry.py
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
CLASSES = ["Crack", "ACrack", "Efflorescence", "Rust", "Cavity", "Spalling", "ExposedRebars"]
BASELINES = {"seg7_segformer_b2", "seg7_deeplabv3plus_resnet50", "seg7_unet_resnet50", "yolo7_yolo11m"}
HARDWARE = "NVIDIA A100-SXM4-40GB (Narval); confirmed in the nvidia-smi header of the Slurm logs"


def sha_table():
    out = {}
    manifest = RES / "archive" / "manifest_2026-11-05" / "sha256_checkpoints.txt"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            digest, path = line.split(maxsplit=1)
            out[path.strip()] = digest
    return out


def family(name, cfg):
    if name.startswith("yolo"):
        return "yolo11m-seg"
    arch, enc = cfg.get("arch"), cfg.get("encoder")
    return {"segformer": f"segformer-{enc.replace('mit_', '')}", "unet": "unet-resnet50",
            "deeplabv3plus": "deeplabv3plus-resnet50"}.get(arch, f"{arch}-{enc}")


def history_stats(name):
    path = RES / "logs" / f"{name}_history.csv"
    if not path.exists():
        return {}
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return {}
    best = max(rows, key=lambda r: float(r["val_miou"]))
    return {"epochs_run": len(rows), "best_epoch_history": int(best["epoch"]),
            "best_val_miou_history": float(best["val_miou"]),
            "last_epoch_val_miou": float(rows[-1]["val_miou"]),
            "last_epoch_train_loss": float(rows[-1]["train_loss"]),
            "last_epoch_val_loss": float(rows[-1]["val_loss"])}


def yolo_stats(name):
    """Ultralytics' own results.csv. Best epoch is derived with its fitness rule
    (0.1 * mAP50 + 0.9 * mAP50-95, box and mask each), so it is marked 'derived'."""
    path = RES / "yolo" / name / "results.csv"
    if not path.exists():
        return {}, {}
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(path))]

    def fit(r):
        f = lambda k: float(r[k])
        return (0.1 * f("metrics/mAP50(B)") + 0.9 * f("metrics/mAP50-95(B)")
                + 0.1 * f("metrics/mAP50(M)") + 0.9 * f("metrics/mAP50-95(M)"))
    best = max(rows, key=fit)
    args = {}
    for line in (RES / "yolo" / name / "args.yaml").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            args[k.strip()] = v.strip()
    stats = {"epochs_run": len(rows), "best_epoch_history": int(float(best["epoch"])),
             "last_epoch_train_loss": float(rows[-1]["train/seg_loss"]),
             "last_epoch_val_loss": float(rows[-1]["val/seg_loss"])}
    return stats, args


def main():
    shas = sha_table()
    names = sorted({p.name[:-len("_val_eval.json")] for p in (RES / "metrics").glob("*_val_eval.json")}
                   | {p.stem for p in (RES / "checkpoints").glob("seg7_*.pt") if not p.stem.endswith("_last")})
    rows = []
    for name in names:
        ev_path = RES / "metrics" / f"{name}_val_eval.json"
        ev = json.loads(ev_path.read_text()) if ev_path.exists() else None
        cfg_path = ROOT / "configs" / "experiments" / f"{name}.json"
        if not cfg_path.exists():
            continue                                   # e.g. the posthoc snapshot copy of a checkpoint
        cfg = json.loads(cfg_path.read_text())
        is_yolo = name.startswith("yolo")
        ckpt = (RES / "yolo" / name / "weights" / "best.pt") if is_yolo else RES / "checkpoints" / f"{name}.pt"
        h, args = (yolo_stats(name) if is_yolo else (history_stats(name), {}))
        sources = [str(cfg_path.relative_to(ROOT))]
        if ev:
            sources.append(f"results/metrics/{name}_val_eval.json")
        if h:
            sources.append(f"results/yolo/{name}/results.csv" if is_yolo else f"results/logs/{name}_history.csv")

        if ev:
            status = "completed and scored on val"
        elif h and h["epochs_run"] < cfg["max_epochs"]:
            status = f"INCOMPLETE: {h['epochs_run']}/{cfg['max_epochs']} epochs (cancelled or still running)"
        else:
            status = "no validation score found"
        group = ("baseline" if name in BASELINES else "seed_repeat" if "_seed" in name else "hparam_search")
        seed = cfg.get("seed", "")
        if is_yolo:
            lr = args.get("lr0", "") if args.get("optimizer", "auto") != "auto" else "auto (AdamW 0.000909 per log)"
            optimizer, loss = args.get("optimizer", ""), "YOLO native (box+seg+cls+dfl)"
            batch, res = cfg["batch_size"], cfg["image_size"]
            max_epochs = cfg["max_epochs"]
        else:
            lr = cfg["lr"]
            optimizer = cfg.get("optimizer", "adam")
            loss = f"dice*{cfg['dice_weight']} + bce*{cfg['bce_weight']}"
            batch, res, max_epochs = cfg["batch_size"], cfg["image_size"], cfg["max_epochs"]
        pc = ev["per_class_iou"] if ev else {}
        row = {
            "experiment_id": name, "group": group, "architecture": family(name, cfg), "seed": seed,
            "config_path": str(cfg_path.relative_to(ROOT)),
            "checkpoint_path": str(ckpt.relative_to(ROOT)) if ckpt.exists() else "",
            "checkpoint_sha256": shas.get(str(ckpt.relative_to(ROOT)), ""),
            "split_evaluated": ev["split"] if ev else "", "max_epochs": max_epochs,
            "epochs_run": h.get("epochs_run", ""), "best_epoch": ev.get("best_epoch", h.get("best_epoch_history", "")) if ev else h.get("best_epoch_history", ""),
            "best_epoch_is_derived": "yes (Ultralytics fitness rule)" if is_yolo else "no (saved in checkpoint)",
            "last_epoch_val_miou": h.get("last_epoch_val_miou", ""),
            "last_epoch_train_loss": h.get("last_epoch_train_loss", ""),
            "last_epoch_val_loss": h.get("last_epoch_val_loss", ""),
            "learning_rate": lr, "optimizer": optimizer, "batch_size": batch, "resolution": res,
            "loss": loss, "val_miou": round(ev["miou"], 4) if ev else "",
            "val_dice": round(ev["mean_dice"], 4) if ev else "",
            **{f"iou_{c}": pc.get(c, "") for c in CLASSES},
            "params_millions": round(ev["parameters"] / 1e6, 2) if ev else "",
            "latency_ms_batch1": ev.get("latency_ms", "") if ev else "",
            "latency_note": ("network forward only, no NMS/mask post-processing, random input, measured right after "
                             "training on a shared node: NOT a clean benchmark" if ev else ""),
            "hardware": HARDWARE, "status": status,
            "metric_protocol": "512x512 cached masks, sigmoid>=0.5, counts summed over split (src/seg_metrics.py)"
                               if not is_yolo else "512x512, instance masks merged per class (max), conf 0.25",
            "provenance": "; ".join(sources),
        }
        rows.append(row)
    out = RES / "experiment_registry.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} experiments -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
