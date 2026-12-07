"""Canonical evaluation of any set of trained segmentation models, all through ONE scorer.

Every model (U-Net, DeepLabV3+, SegFormer, YOLO11m-seg) sees the same 512 x 512 network input (the
cached, squashed photo used in training) and is scored with src/evaluation/metrics.py under two
protocols, in the same pass over the images:

  cached512 : prediction and ground truth both at 512 x 512, exactly like the numbers reported so far.
              Used to prove the canonical scorer reproduces them.
  original  : probabilities are upsampled (bilinear) to each photo's ORIGINAL size and compared with
              ground-truth polygons rasterised at that original size. This is the protocol to quote.

Checkpoints are looked up by experiment id in results/experiment_registry.csv. Thresholds are 0.5
unless --thresholds points to a JSON {experiment_id: [7 numbers]} chosen on validation and frozen.

    python scripts/evaluate_models.py --split val --models seg7_segformer_b2 yolo7_yolo11m
    python scripts/evaluate_models.py --split val --models ... --limit 20      # smoke test

The test split is only accepted together with --confirm-test (see docs/TEST_PROTOCOL.md).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import load_table                                              # noqa: E402
from src.evaluation.instances import instances_to_semantic                      # noqa: E402
from src.evaluation.metrics import SegmentationMetrics                          # noqa: E402
from src.data.segmentation import SegDataset, annotation_path, cache_dir, subset_stems   # noqa: E402
from src.models.segmentation import build_model                                           # noqa: E402

SEVEN = ["Crack", "ACrack", "Efflorescence", "Rust", "Cavity", "Spalling", "ExposedRebars"]
RES = ROOT / "results"


def rasterise_original(shapes, width, height, device):
    """Ground truth at the photo's own resolution: bool (7, H, W)."""
    canvases = [Image.new("1", (width, height), 0) for _ in SEVEN]
    pens = [ImageDraw.Draw(c) for c in canvases]
    for s in shapes:
        if s["label"] in SEVEN:
            pens[SEVEN.index(s["label"])].polygon([tuple(p) for p in s["points"]], outline=1, fill=1)
    return torch.from_numpy(np.stack([np.asarray(c, dtype=bool) for c in canvases])).to(device)


def load_models(ids, device):
    registry = {r["experiment_id"]: r for r in csv.DictReader(open(RES / "experiment_registry.csv"))}
    models = {}
    for name in ids:
        row = registry[name]
        if name.startswith("yolo"):
            from ultralytics import YOLO
            cfg = json.loads((ROOT / row["config_path"]).read_text())
            models[name] = {"kind": "yolo", "net": YOLO(str(ROOT / row["checkpoint_path"])), "conf": cfg["conf"]}
        else:
            ck = torch.load(ROOT / row["checkpoint_path"], map_location="cpu", weights_only=False)
            net = build_model(ck["config"], pretrained=False)
            net.load_state_dict(ck["state_dict"])
            models[name] = {"kind": "semantic", "net": net.to(device).eval()}
            assert ck["config"]["image_size"] == 512, f"{name}: this script feeds 512 px inputs"
    return models


@torch.no_grad()
def predict(model, x, path, device):
    """Returns probabilities or a 0/1 map, float (1, 7, 512, 512), on the device."""
    if model["kind"] == "semantic":
        return torch.sigmoid(model["net"](x))
    r = model["net"].predict(str(path), imgsz=512, conf=model["conf"], retina_masks=True, verbose=False,
                             device=0 if device.type == "cuda" else "cpu")[0]
    if r.masks is None:
        return torch.zeros(1, 7, 512, 512, device=device)
    sem = instances_to_semantic(r.masks.data.cpu(), r.boxes.cls.cpu().long(), 7, r.boxes.conf.cpu(), model["conf"])
    return sem.float()[None].to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=0, help="only the first N photos (smoke test)")
    p.add_argument("--thresholds", help="JSON {experiment_id: [7 thresholds]} chosen on validation")
    p.add_argument("--out", default=None)
    p.add_argument("--confirm-test", action="store_true", help="required for --split test")
    p.add_argument("--no-original", action="store_true", help="skip the original-resolution protocol")
    a = p.parse_args()
    if a.split == "test" and not a.confirm_test:
        raise SystemExit("refusing to touch the test split without --confirm-test (docs/TEST_PROTOCOL.md)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thr = json.loads(Path(a.thresholds).read_text()) if a.thresholds else {}
    table = load_table()
    stems = subset_stems(table, a.split)
    paths = dict(zip(stems, table.loc[table["subset"] == a.split, "image_path"]))
    if a.limit:
        stems = stems[:a.limit]
    data = SegDataset(stems, 512, classes=SEVEN)
    models = load_models(a.models, device)
    prots = ["cached512"] + ([] if a.no_original else ["original"])
    met = {(m, pr): SegmentationMetrics(SEVEN, thr.get(m, 0.5), cooccurrence=(pr == "original")) for m in models for pr in prots}
    start = time.time()
    for i, stem in enumerate(stems):
        x, y = data[i]
        x, y = x[None].to(device), y[None].to(device) > 0.5
        gt_orig = None
        if "original" in prots:
            d = json.loads(annotation_path(paths[stem]).read_text())
            h, w = d["imageHeight"], d["imageWidth"]
            gt_orig = rasterise_original(d["shapes"], w, h, device)[None]
        for name, m in models.items():
            prob = predict(m, x, cache_dir(512) / f"{stem}.jpg", device)
            t = torch.as_tensor(thr.get(name, 0.5), device=device, dtype=torch.float32)
            t = t.view(1, -1, 1, 1) if t.ndim else t
            met[(name, "cached512")].update(prob >= t, y)
            if gt_orig is not None:
                big = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)
                met[(name, "original")].update(big >= t, gt_orig)
                del big
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(stems)} photos, {time.time() - start:.0f}s", flush=True)
    out_dir = RES / "metrics" / "canonical" / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    legacy = {r["experiment_id"]: r for r in csv.DictReader(open(RES / "experiment_registry.csv"))}
    result = {}
    for (name, pr), m in met.items():
        s = m.summary()
        s["thresholds"] = thr.get(name, 0.5)
        result.setdefault(name, {})[pr] = s
        m.per_class().to_csv(out_dir / f"{name}__{pr}_per_class.csv", index=False)
        if m.cooc is not None:
            m.cooccurrence_table().to_csv(out_dir / f"{name}__{pr}_cooccurrence.csv")
        print(f"{name:42s} {pr:9s} mIoU {s['macro_miou']:.4f}  Dice {s['macro_dice']:.4f}"
              + (f"   (previously reported {float(legacy[name]['val_miou']):.4f})" if pr == "cached512" and a.split == "val" and legacy[name]["val_miou"] else ""))
    meta = {"split": a.split, "photos": len(stems), "limit": a.limit, "torch": torch.__version__, "device": str(device),
            "protocols": prots, "results": result}
    path = Path(a.out) if a.out else out_dir / ("smoke.json" if a.limit else "canonical_summary.json")
    path.write_text(json.dumps(meta, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
