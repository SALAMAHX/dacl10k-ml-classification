"""Run a trained checkpoint on new images (DACL10K photos, phone photos, RealSense frames, ...).

Usage (from the project folder):
    .venv/bin/python classification/predict.py --checkpoint results/checkpoints/binary_finetune_lr1e-4.pt \
        --image path/to/frame.png [--image another.jpg | --image a_folder/] [--out results/predictions]

Works on its own: it needs only the checkpoint file and the image.
Note: the models were trained and evaluated on DACL10K only. Scores on UGV / RealSense images are
untested until labelled UGV images are collected and evaluated.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # allow `python classification/predict.py`
from src.data.dataset import load_image, prepare_image                    # noqa: E402
from classification.models import build_resnet18                                # noqa: E402

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_checkpoint(path, device="cpu"):
    """Rebuild the network and load the trained weights. Returns (model, checkpoint metadata)."""
    meta = torch.load(path, map_location=device, weights_only=True)
    model = build_resnet18(len(meta["class_names"]), pretrained=False)  # weights come from the file
    model.load_state_dict(meta["state_dict"])
    return model.to(device).eval(), meta


def to_input(image, meta):
    """PIL image (already EXIF-rotated) -> normalised (1, 3, H, W) tensor, exactly as in training."""
    image = prepare_image(image, meta["image_size"])
    x = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
    x = (x - torch.tensor(meta["mean"]).view(3, 1, 1)) / torch.tensor(meta["std"]).view(3, 1, 1)
    return x.unsqueeze(0)


@torch.no_grad()
def predict(model, meta, image):
    """Returns a list of (class name, probability, predicted yes/no), most likely first."""
    device = next(model.parameters()).device
    probs = torch.sigmoid(model(to_input(image, meta).to(device)))[0].cpu().numpy()
    rows = [(c, float(p), bool(p >= t))
            for c, p, t in zip(meta["class_names"], probs, meta["thresholds"])]
    return sorted(rows, key=lambda r: -r[1])


def predict_file(model, meta, path):
    return predict(model, meta, load_image(path, meta["image_size"]))   # identical to training


def predict_array(model, meta, array, bgr=False):
    """For live frames, e.g. from pyrealsense2 (np.uint8, H x W x 3). Set bgr=True for bgr8 streams."""
    if bgr:
        array = array[..., ::-1]
    return predict(model, meta, Image.fromarray(np.ascontiguousarray(array)))


def save_visualization(path, rows, out_path, top=6):
    """Image on the left, probability bars on the right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = rows[:top]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    a.imshow(load_image(path, 512))
    a.set_title(Path(path).name, fontsize=9)
    a.axis("off")
    names = [r[0] for r in rows][::-1]
    b.barh(names, [r[1] for r in rows][::-1],
           color=["tab:red" if r[2] else "tab:gray" for r in rows][::-1])
    b.set_xlim(0, 1)
    b.set_xlabel("probability (red = predicted present)")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Predict defects on new images.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", action="append", required=True, help="file or folder; repeatable")
    parser.add_argument("--out", default="results/predictions", help="folder for visualizations")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model, meta = load_checkpoint(args.checkpoint, args.device)
    paths = []
    for item in map(Path, args.image):
        paths += sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_TYPES) \
            if item.is_dir() else [item]
    print(f"model: {Path(args.checkpoint).name} | task: {meta['task']} | {len(paths)} image(s)")
    for path in paths:
        rows = predict_file(model, meta, path)
        present = [r[0] for r in rows if r[2]] or ["nothing above threshold"]
        print(f"\n{path.name}: predicted -> {', '.join(present)}")
        for name, p, yes in rows[:6]:
            print(f"   {name:<14s} {p:6.3f} {'YES' if yes else ''}")
        save_visualization(path, rows, Path(args.out) / f"{path.stem}_prediction.png")
    print(f"\nvisualizations saved in {args.out}/")


if __name__ == "__main__":
    main()
