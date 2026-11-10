"""End-to-end smoke test of the moved code paths on a few validation photos (CPU is enough).

It exercises: dataset loading, the training-loop evaluation function, the report writer, YOLO evaluation, the
inference interface and the canonical metrics, using real checkpoints. Reports are written to a temporary folder, so
no original result file is touched.   python scripts/smoke_test.py [--photos 4]
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.evaluation.semantic as sem                                          # noqa: E402
import src.evaluation.yolo as yev                                              # noqa: E402
from src.data.dataset import load_table                                        # noqa: E402
from src.data.segmentation import SegDataset, subset_stems                     # noqa: E402
from src.inference.segmenter import CLASSES, Segmenter                         # noqa: E402
from src.models.segmentation import build_model                                # noqa: E402
from src.training.segmentation import evaluate                                 # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--photos", type=int, default=4); n = ap.parse_args().photos
tmp = Path(tempfile.mkdtemp(prefix="dacl_smoke_")); (tmp / "metrics").mkdir()
sem.RESULTS = tmp                                                              # report files go to the temp folder
stems = subset_stems(load_table(), "val")[:n]
ok = []

# 1. semantic model: build, load, evaluate over a mini loader, write a report
ck = torch.load(ROOT / "results/checkpoints/seg7_unet_resnet50.pt", map_location="cpu", weights_only=False)
net = build_model(ck["config"], pretrained=False); net.load_state_dict(ck["state_dict"])
loader = torch.utils.data.DataLoader(SegDataset(stems, 512, classes=CLASSES), 2)
_, counter = evaluate(net.eval(), loader, torch.device("cpu"), class_names=CLASSES)
rep = sem.save_report("smoke_unet", "val", counter, CLASSES, {})
assert (tmp / "metrics" / "smoke_unet_val_eval.json").exists() and 0 <= rep["miou"] <= 1; ok.append("semantic evaluate + report")

# 2. YOLO evaluation on the same few photos
yev.subset_stems = lambda table, split: stems
cfg = json.loads((ROOT / "configs/experiments/yolo7_yolo11m.json").read_text())
rep = yev.evaluate_split(cfg, "val")
assert (tmp / "metrics" / "yolo7_yolo11m_val_eval.json").exists(); ok.append("YOLO evaluate_split")

# 3. inference interface on a cached photo, both model kinds
from PIL import Image                                                           # noqa: E402
from src.data.segmentation import cache_dir                                     # noqa: E402
rgb = __import__("numpy").array(Image.open(cache_dir(512) / f"{stems[0]}.jpg").convert("RGB"))
for path in ("results/checkpoints/seg7_segformer_b2.pt", "results/yolo/yolo7_yolo11m/weights/best.pt"):
    out = Segmenter(ROOT / path, device="cpu").predict(rgb)
    assert out["masks"].shape == (7, 512, 512) and set(out["timing_ms"]) == {"preprocess", "network", "postprocess"}
ok.append("Segmenter (semantic and YOLO)")
print("SMOKE TEST PASSED:", "; ".join(ok), f"(temp reports in {tmp})")
