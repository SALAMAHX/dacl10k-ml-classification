"""Segment new images with a trained checkpoint.

  python scripts/predict.py --checkpoint runs/dinov2_l_upernet_s42/ckpt/latest.pt --model dinov2_l_upernet --input photos/ --output predictions/

Each image is squashed to 640 x 640 (as in training), the 19 sigmoid probabilities are resized back to the original size (bilinear) and
thresholded. Writes per image: <stem>.npz (masks: bool array (19, H, W) in the class order of src/data.py; probs if --save_probs) and
<stem>_overlay.jpg (the 7 defect classes drawn over the image). --tta averages the image and its horizontal mirror."""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, torch.nn.functional as F, cv2
from src import data as D, models as M

COLORS = {"Crack": (230, 25, 75), "ACrack": (245, 130, 48), "Efflorescence": (255, 225, 25), "Rust": (170, 110, 40), "Cavity": (145, 30, 180),
          "Spalling": (70, 240, 240), "ExposedRebars": (240, 50, 230)}                                                           # RGB


@torch.no_grad()
def probabilities(net, rgb, dev, tta=False):
    x = D.prep(torch.from_numpy(cv2.resize(rgb, (D.SIZE, D.SIZE), interpolation=cv2.INTER_AREA))[None].to(dev)).contiguous(memory_format=torch.channels_last)
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        p = torch.sigmoid(net(x).float())
        if tta: p = (p + torch.sigmoid(net(torch.flip(x, [3])).float()).flip(3)) / 2
    return F.interpolate(p, size=rgb.shape[:2], mode="bilinear", align_corners=False)[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--model", default="dinov2_l_upernet", choices=list(M.DEFAULT_LR))
    ap.add_argument("--input", required=True, help="an image or a folder of images"); ap.add_argument("--output", default="predictions")
    ap.add_argument("--threshold", type=float, default=0.5); ap.add_argument("--tta", action="store_true"); ap.add_argument("--save_probs", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); a = ap.parse_args()
    src, out = Path(a.input), Path(a.output); out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in (src.iterdir() if src.is_dir() else [src]) if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
    net = M.load(a.model, a.checkpoint, a.device)
    for f in files:
        rgb = cv2.imread(str(f), cv2.IMREAD_COLOR)[:, :, ::-1].copy(); p = probabilities(net, rgb, a.device, a.tta); m = p >= a.threshold
        np.savez_compressed(out / f"{f.stem}.npz", masks=m, classes=np.array(D.CLASSES), **({"probs": p.astype(np.float16)} if a.save_probs else {}))
        ov = rgb.astype(np.float32)
        for c, col in COLORS.items(): ov[m[D.CLASSES.index(c)]] = 0.5 * ov[m[D.CLASSES.index(c)]] + 0.5 * np.array(col, np.float32)
        cv2.imwrite(str(out / f"{f.stem}_overlay.jpg"), ov.astype(np.uint8)[:, :, ::-1])
        print(f.name, {c: round(float(m[D.CLASSES.index(c)].mean()) * 100, 2) for c in COLORS if m[D.CLASSES.index(c)].any()}, flush=True)


if __name__ == "__main__":
    main()
