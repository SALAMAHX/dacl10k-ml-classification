"""YOLO instance segmentation (Ultralytics, AGPL-3.0) on the same photos, classes and metric.

YOLO predicts separate objects (instances), each with a class, a confidence and its own mask.
To compare it with the semantic models, all instance masks of one class are merged into one
yes/no map and scored by the same canonical scorer as every other model (src/evaluation/yolo.py).

Training is started through scripts/run_benchmark.py (`--config configs/experiments/yolo7_*.json`); scoring through
scripts/evaluate_models.py.

YOLO uses its own training recipe (mosaic augmentation, its own losses, SGD/AdamW chosen
automatically, best epoch by its mask mAP). That is how YOLO is normally used, but it is a
different recipe from the semantic models; keep that in mind when comparing.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import RESULTS, load_table
from src.data.segmentation import SUBSETS, annotation_path, cache_dir, config_classes
from src.training.utils import get_device

YOLO_SUBSET = {"train": "train", "val": "val", "test": "test"}


def dataset_dir(cfg):
    return RESULTS / "cache" / f"yolo_{cfg['name']}_{cfg['image_size']}"


def polygon_line(class_id, points, width, height):
    """One YOLO label line: class id, then x y pairs normalised to 0..1."""
    xy = np.clip(np.asarray(points, dtype=float) / [width, height], 0, 1)
    return f"{class_id} " + " ".join(f"{v:.6f}" for v in xy.ravel())


def prepare(cfg):
    """Copy the cached 512 px photos and write one label file per photo (empty = no defect)."""
    root, classes = dataset_dir(cfg), config_classes(cfg)
    class_id = {c: i for i, c in enumerate(classes)}
    table = load_table()
    for subset in SUBSETS:
        (root / "images" / subset).mkdir(parents=True, exist_ok=True)
        (root / "labels" / subset).mkdir(parents=True, exist_ok=True)
        for image_path in table.loc[table["subset"] == subset, "image_path"]:
            stem = Path(image_path).stem
            target = root / "images" / subset / f"{stem}.jpg"
            if not target.exists():
                shutil.copyfile(cache_dir(cfg["image_size"]) / f"{stem}.jpg", target)
            d = json.loads(annotation_path(image_path).read_text())
            lines = [polygon_line(class_id[s["label"]], s["points"], d["imageWidth"], d["imageHeight"])
                     for s in d["shapes"] if s["label"] in class_id]
            (root / "labels" / subset / f"{stem}.txt").write_text("\n".join(lines))
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\n"
                    f"test: images/test\nnames:\n"
                    + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)))
    return yaml


def ultralytics_device():
    device = get_device()
    return 0 if device.type == "cuda" else device.type


def finished(last):
    """Ultralytics marks a completed run by setting epoch to -1 in weights/last.pt."""
    return torch.load(last, map_location="cpu", weights_only=False)["epoch"] == -1


def train(cfg, yaml, resume=False):
    """resume=True continues from Ultralytics' own weights/last.pt if a run was interrupted.

    Resuming a finished run is not an error in Ultralytics: it silently starts a new demo
    training instead, so a finished run is detected here and left alone."""
    from ultralytics import YOLO
    last = RESULTS / "yolo" / cfg["name"] / "weights" / "last.pt"
    if resume and last.exists():
        if finished(last):
            print(f"{cfg['name']}: training already finished")
        else:
            YOLO(str(last)).train(resume=True)
        return
    model = YOLO(cfg["weights"])
    model.train(data=str(yaml), imgsz=cfg["image_size"], epochs=cfg["max_epochs"],
                batch=cfg["batch_size"], seed=cfg["seed"], workers=cfg["num_workers"],
                device=ultralytics_device(), project=str(RESULTS / "yolo"), name=cfg["name"],
                exist_ok=True, fraction=cfg.get("fraction", 1.0), plots=True,
                **cfg.get("train_args", {}))   # optional Ultralytics settings: lr0, optimizer, ...
