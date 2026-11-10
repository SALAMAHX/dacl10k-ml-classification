"""Segment a new RGB photo (or a folder of photos): per-class masks and an overlay.

    python -m src.inference.cli --checkpoint results/checkpoints/seg7_tune_b5_adamw6e-5_dec10.pt \
        --image frame.jpg --out results/predictions/frame

Writes <out>/<photo>_overlay.png and <out>/<photo>_<class>.png (white = defect, same size as the photo).
Only classes with at least one predicted pixel get a mask file. Prints the timing breakdown per photo.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.inference.segmenter import CLASSES, Segmenter
from src.visualization.overlay import COLORS, overlay


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True, help="a photo or a folder of photos")
    p.add_argument("--out", default="results/predictions")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    src = Path(a.image)
    photos = sorted(x for x in src.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"}) if src.is_dir() else [src]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seg = Segmenter(a.checkpoint, device=a.device)
    for path in photos:
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
        r = seg.predict(rgb)
        Image.fromarray((overlay(rgb, r["masks"]) * 255).astype(np.uint8)).save(out / f"{path.stem}_overlay.png")
        found = []
        for j, c in enumerate(CLASSES):
            if r["masks"][j].any():
                Image.fromarray((r["masks"][j] * 255).astype(np.uint8)).save(out / f"{path.stem}_{c}.png")
                found.append(c)
        t = r["timing_ms"]
        print(f"{path.name}: {', '.join(found) or 'no defect found'} | preprocess {t['preprocess']:.0f} ms, "
              f"network {t['network']:.0f} ms, postprocess {t['postprocess']:.0f} ms")


if __name__ == "__main__":
    main()
