"""Multi-label segmentation data: polygons -> 19-channel masks, a resized cache, and the Dataset.

A pixel can belong to several classes (Rust on ExposedRebars), so the target is 19 independent
yes/no maps instead of one class number per pixel. The original dataset is only ever read.

Usage (from the project folder, takes a few minutes, needed once per image size):
    .venv/bin/python -m src.seg_data 512
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from src.data.dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD, RESULTS, load_table

CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
SUBSETS = ["train", "val", "test"]


def config_classes(cfg):
    """The classes a config trains on: its "classes" list, or all 19."""
    return cfg.get("classes", CLASSES)


def cache_dir(size):
    return RESULTS / "cache" / f"seg_{size}"


def polygons_to_masks(shapes, width, height, size):
    """Labelme shapes -> bool array (19, size, size). Polygons of one class are merged.

    Coordinates are scaled by size/width and size/height: the same squashing applied to the photo.
    """
    canvases = [Image.new("1", (size, size), 0) for _ in CLASSES]
    pens = [ImageDraw.Draw(c) for c in canvases]
    for shape in shapes:
        points = [(x * size / width, y * size / height) for x, y in shape["points"]]
        pens[CLASS_INDEX[shape["label"]]].polygon(points, outline=1, fill=1)
    return np.stack([np.asarray(c, dtype=bool) for c in canvases])


def annotation_path(image_path):
    """.../images/<split>/<name>.jpg -> .../annotations/<split>/<name>.json"""
    p = Path(image_path)
    return p.parents[2] / "annotations" / p.parent.name / f"{p.stem}.json"


def cache_one(image_path, out_dir, size):
    """Save one resized photo (JPEG) and its bit-packed masks. EXIF rotation is applied first."""
    stem = Path(image_path).stem
    d = json.loads(annotation_path(image_path).read_text())
    with Image.open(image_path) as im:
        upright = ImageOps.exif_transpose(im).convert("RGB")
    if upright.size != (d["imageWidth"], d["imageHeight"]):
        raise ValueError(f"{stem}: photo {upright.size} does not match its annotation")
    upright.resize((size, size), Image.BILINEAR).save(out_dir / f"{stem}.jpg", quality=95)
    masks = polygons_to_masks(d["shapes"], d["imageWidth"], d["imageHeight"], size)
    np.save(out_dir / f"{stem}.npy", np.packbits(masks))


def build_cache(size, n_jobs=6):
    """Resize every labelled photo once, so training does not decode 12-megapixel JPEGs each epoch."""
    from joblib import Parallel, delayed
    out_dir = cache_dir(size)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = load_table()
    paths = table[table["subset"].isin(SUBSETS)]["image_path"].tolist()
    todo = [p for p in paths if not (out_dir / f"{Path(p).stem}.npy").exists()]
    Parallel(n_jobs=n_jobs, batch_size=8)(delayed(cache_one)(p, out_dir, size) for p in todo)
    print(f"{len(paths)} photos cached in {out_dir} ({len(todo)} new)")


class SegDataset(torch.utils.data.Dataset):
    """Gives (image tensor (3, H, W), mask tensor (19, H, W)) from the cache.

    Flips are applied to photo and masks together, otherwise the answers would no longer line up.
    classes: names of the classes to return (default: all 19, in CLASSES order). The other
    channels are dropped; each class is its own yes/no map, so this changes nothing for the rest.
    """

    def __init__(self, stems, size, augment=False, classes=None):
        self.stems = list(stems)
        self.size = size
        self.channels = [CLASS_INDEX[c] for c in (classes or CLASSES)]
        self.dir = cache_dir(size)
        self.augment = augment
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        stem = self.stems[i]
        with Image.open(self.dir / f"{stem}.jpg") as im:
            image = im.convert("RGB")
        bits = np.load(self.dir / f"{stem}.npy")
        n = len(CLASSES)
        masks = np.unpackbits(bits, count=n * self.size ** 2).reshape(n, self.size, self.size)
        masks = masks[self.channels]
        if self.augment:
            factors = 0.8 + 0.4 * torch.rand(2)                     # brightness, contrast in [0.8, 1.2]
            image = ImageEnhance.Brightness(image).enhance(factors[0].item())
            image = ImageEnhance.Contrast(image).enhance(factors[1].item())
        x = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
        y = torch.from_numpy(masks.astype(np.float32))
        if self.augment:
            if torch.rand(1).item() < 0.5:
                x, y = x.flip(2), y.flip(2)                         # left-right
            if torch.rand(1).item() < 0.5:
                x, y = x.flip(1), y.flip(1)                         # upside down
        return (x - self.mean) / self.std, y


def subset_stems(table, subset):
    return [Path(p).stem for p in table.loc[table["subset"] == subset, "image_path"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("size", type=int, nargs="?", default=512)
    build_cache(parser.parse_args().size)
