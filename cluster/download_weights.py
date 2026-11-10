"""Download every pretrained weight file the benchmark uses, so jobs can run without internet.

ImageNet encoders (U-Net, DeepLabV3+, SegFormer) go to the Hugging Face cache in ~/.cache, which
compute nodes can read. The YOLO starting weights go next to the project, where the config names
them, plus the font Ultralytics uses for its plots.
Run from the project folder on a login node: python cluster/download_weights.py
"""
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
os.chdir(PROJECT)

from scripts.run_benchmark import MODELS                       # noqa: E402
from src.models.segmentation import build_model                  # noqa: E402

for short_name, path in MODELS.items():
    cfg = json.loads((PROJECT / path).read_text())
    if cfg.get("task") == "instance_segmentation":
        from ultralytics import YOLO
        from ultralytics.utils.checks import check_font
        YOLO(cfg["weights"])
        check_font("Arial.ttf")
    else:
        build_model(cfg, pretrained=True)
    print(f"ok: {short_name} ({cfg['name']})", flush=True)
