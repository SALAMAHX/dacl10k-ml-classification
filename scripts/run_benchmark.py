"""Run the 7-class segmentation benchmark: train every model, score it on val, compare.

    python run_benchmark.py                          # everything, in order
    python run_benchmark.py --models segformer unet  # only some models
    python run_benchmark.py --plan                   # show what would run, run nothing

Safe to stop and start again: finished models are skipped and an interrupted one continues
after its last completed epoch. On macOS the computer is kept awake while this runs (plug in
the charger: macOS still sleeps on battery). The test split is never used here.

Results: results/metrics/seg7_comparison_val.csv (one row per model) plus each model's own
per-class table, log and checkpoint (see src/training/segmentation.py and src/evaluation/semantic.py).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))   # project root (run as a script)

from src.data.dataset import RESULTS
from src.data.segmentation import build_cache, cache_dir

MODELS = {                                        # short name -> config, in the order they run
    "segformer": "configs/experiments/seg7_segformer_b2.json",
    "deeplab": "configs/experiments/seg7_deeplabv3plus_resnet50.json",
    "unet": "configs/experiments/seg7_unet_resnet50.json",
    "yolo": "configs/experiments/yolo7_yolo11m.json",
}


def load_config(path):
    with open(path) as f:
        return json.load(f)


def status(cfg):
    """'done' (scored on val), 'trained' (needs scoring), 'partial' (can resume) or 'new'."""
    name = cfg["name"]
    if (RESULTS / "metrics" / f"{name}_val_eval.json").exists():
        return "done"
    if cfg.get("task") == "instance_segmentation":
        weights = RESULTS / "yolo" / name / "weights"
        return "partial" if (weights / "last.pt").exists() else "new"
    if (RESULTS / "metrics" / f"{name}_summary.json").exists():
        return "trained"
    return "partial" if (RESULTS / "checkpoints" / f"{name}_last.pt").exists() else "new"


def keep_awake():
    """macOS only: caffeinate exits by itself when this process ends."""
    if platform.system() == "Darwin":
        subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])


def report_device(require_gpu):
    """Print the device every model will use; stop early if a GPU was required but is missing."""
    import torch
    from src.training.utils import get_device
    device = get_device()
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else ""
    print(f"device: {device} {name}".rstrip(), flush=True)
    if require_gpu and device.type != "cuda":
        raise SystemExit("no CUDA GPU visible to PyTorch: check the job's --gpus-per-node request "
                         "and that the CUDA build of torch is installed (cluster/README.md)")


def run_model(cfg):
    if cfg.get("task") == "instance_segmentation":
        from src.evaluation.yolo import evaluate_split
        from src.training import yolo
        yolo.train(cfg, yolo.prepare(cfg), resume=True)
        evaluate_split(cfg, "val")
    else:
        from src.evaluation import semantic
        from src.training import segmentation
        if status(cfg) != "trained":
            segmentation.run_experiment(cfg, resume=True)
        semantic.main(RESULTS / "checkpoints" / f"{cfg['name']}.pt", "val")


def comparison_table(configs):
    rows = []
    for cfg in configs:
        path = RESULTS / "metrics" / f"{cfg['name']}_val_eval.json"
        if path.exists():
            s = json.loads(path.read_text())
            rows.append({"model": cfg["name"], "miou": s["miou"], **s["per_class_iou"],
                         "params_m": round(s["parameters"] / 1e6, 1),
                         "latency_ms": s["latency_ms"], "device": s["device"]})
    table = pd.DataFrame(rows)
    if len(table):
        table.to_csv(RESULTS / "metrics" / "seg7_comparison_val.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--config", help="run just this one config file (e.g. a tuning variant); "
                        "the shared comparison table is then left untouched")
    parser.add_argument("--plan", action="store_true", help="only show what would run")
    parser.add_argument("--require-gpu", action="store_true",
                        help="stop instead of training on CPU / MPS (used by the cluster jobs)")
    args = parser.parse_args()
    configs = [load_config(args.config)] if args.config else [load_config(MODELS[m]) for m in args.models]

    for cfg in configs:
        print(f"{cfg['name']:32s} {status(cfg)}")
    if args.plan:
        return

    report_device(args.require_gpu)
    keep_awake()
    if not any(cache_dir(512).glob("*.npy")):
        build_cache(512)
    for cfg in configs:
        if status(cfg) == "done":
            continue
        start = time.time()
        print(f"\n===== {cfg['name']} ({status(cfg)}) =====", flush=True)
        run_model(cfg)
        print(f"===== {cfg['name']} finished in {(time.time() - start) / 3600:.1f} h =====",
              flush=True)

    if args.config:
        return
    table = comparison_table(configs)
    print("\nValidation IoU (test split untouched):")
    print(table.round(3).to_string(index=False) if len(table) else "no finished models yet")


if __name__ == "__main__":
    sys.exit(main())
