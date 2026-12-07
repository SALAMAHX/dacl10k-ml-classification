"""Reading DACL10K: dataset path, labels, splits, image loading, and the PyTorch Dataset.

The dataset itself is never copied or modified. We only READ the original JPEG and JSON files
from the folder named in configs/dataset/local.json (or the DACL10K_ROOT environment variable).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results"
SEED = 42

# The 19 annotation classes, in the order the dataset README lists them.
DAMAGE_CLASSES = ["Crack", "ACrack", "Wetspot", "Efflorescence", "Rust", "Rockpocket", "Hollowareas",
                  "Cavity", "Spalling", "Graffiti", "Weathering", "Restformwork", "ExposedRebars"]
OBJECT_CLASSES = ["Bearing", "EJoint", "Drainage", "PEquipment", "JTape", "WConccor"]
CLASSES = DAMAGE_CLASSES + OBJECT_CLASSES

# ResNet-18 was pretrained on ImageNet photos normalised with these numbers, so ours must be too.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------------------------
# 1. Where is the dataset?
# ---------------------------------------------------------------------------------------------
def get_data_root():
    """Return the dataset folder (the one containing images/ and annotations/)."""
    if os.environ.get("DACL10K_ROOT"):
        root = Path(os.environ["DACL10K_ROOT"])
    else:
        config = PROJECT_ROOT / "configs" / "dataset" / "local.json"
        if not config.exists():
            raise FileNotFoundError("Copy configs/dataset/local.example.json to configs/dataset/local.json and set "
                                    "'data_root', or set the DACL10K_ROOT environment variable.")
        root = Path(json.loads(config.read_text())["data_root"])
    if not (root / "annotations" / "train").is_dir():
        raise FileNotFoundError(f"{root} does not look like dacl10k_v2_devphase (no annotations/train).")
    return root


# ---------------------------------------------------------------------------------------------
# 2. One table row per image: labels from the JSON + facts about the image file
# ---------------------------------------------------------------------------------------------
def polygon_area(points):
    """Area of one polygon with the shoelace formula (points = [[x, y], ...])."""
    p = np.asarray(points, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def read_annotation(json_path):
    """Turn one segmentation JSON into image-level facts (this is the 'polygons -> labels' step)."""
    d = json.loads(Path(json_path).read_text())
    labels = [s["label"] for s in d["shapes"]]
    image_area = d["imageWidth"] * d["imageHeight"]
    crack_area = sum(polygon_area(s["points"]) for s in d["shapes"] if s["label"] == "Crack")
    row = {"width": d["imageWidth"], "height": d["imageHeight"], "n_regions": len(labels),
           "labels": "|".join(sorted(set(labels))),
           # fraction of the photo covered by Crack polygons (overlaps counted twice, so capped at 1)
           "crack_area_frac": min(crack_area / image_area, 1.0)}
    for c in CLASSES:
        row[c] = int(c in labels)          # 1 if at least one polygon of class c exists
    return row


def image_file_info(path):
    """Read one image file once: checksum, stored size, EXIF orientation, a tiny fingerprint."""
    data = Path(path).read_bytes()
    info = {"md5": hashlib.md5(data).hexdigest(), "readable": True}
    try:
        with Image.open(path) as im:
            info["file_width"], info["file_height"] = im.size
            info["exif_orientation"] = im.getexif().get(0x0112, 1)
            im.draft("L", (64, 64))                       # fast reduced-size JPEG decode
            small = ImageOps.exif_transpose(im).convert("L").resize((9, 8))
        px = np.asarray(small, dtype=np.int16)
        bits = (px[:, 1:] > px[:, :-1]).ravel()          # "difference hash": 64 bits
        info["dhash"] = f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"
    except Exception:
        info.update(readable=False, file_width=-1, file_height=-1, exif_orientation=-1, dhash="")
    return info


def build_index(root=None, n_jobs=6):
    """Scan every official folder and return one DataFrame row per image."""
    from joblib import Parallel, delayed
    root = Path(root or get_data_root())
    rows = []
    for split in ["train", "validation", "testdev"]:
        for img in sorted((root / "images" / split).glob("*.jpg")):
            row = {"filename": img.name, "split": split, "rel_path": f"images/{split}/{img.name}"}
            ann = root / "annotations" / split / f"{img.stem}.json"
            row["has_annotation"] = ann.exists()
            if ann.exists():
                row.update(read_annotation(ann))
            rows.append(row)
    df = pd.DataFrame(rows)
    infos = Parallel(n_jobs=n_jobs)(delayed(image_file_info)(root / p) for p in df["rel_path"])
    df = pd.concat([df, pd.DataFrame(infos)], axis=1)
    int_cols = CLASSES + ["n_regions", "width", "height"]
    df[int_cols] = df[int_cols].astype("Int64")       # nullable ints: testdev has no labels (<NA>)
    return df


# ---------------------------------------------------------------------------------------------
# 3. Splits: official partitions preserved; a validation set carved out of official train
# ---------------------------------------------------------------------------------------------
def make_splits(index, val_fraction=0.15, seed=SEED):
    """Add a 'subset' column: train / val / test / unlabeled / dropped_duplicate.

    official train      -> our train (85%) + our val (15%, stratified by Crack) for tuning
    official validation -> our test (held out, used only for final numbers)
    official testdev    -> unlabeled (inference demos only, never scored)
    """
    from sklearn.model_selection import train_test_split
    df = index.copy()
    df["subset"] = df["split"].map({"train": "train", "validation": "test", "testdev": "unlabeled"})
    # Byte-identical files: keep one copy. Priority test > train > unlabeled, so the
    # official held-out set is never shrunk and no exact copy of a test image stays in train.
    priority = df["split"].map({"validation": 0, "train": 1, "testdev": 2})
    order = priority.sort_values(kind="stable").index
    duplicate = df.loc[order].duplicated("md5", keep="first").reindex(df.index)
    df.loc[duplicate, "subset"] = "dropped_duplicate"
    train_rows = df.index[df["subset"] == "train"]
    _, val_rows = train_test_split(train_rows, test_size=val_fraction, random_state=seed,
                                   stratify=df.loc[train_rows, "Crack"].astype(int))
    df.loc[val_rows, "subset"] = "val"
    return df


def load_table(rebuild=False):
    """Load the saved index + splits (results/metrics/splits.csv), building it the first time."""
    path = RESULTS / "metrics" / "splits.csv"
    if path.exists() and not rebuild:
        df = pd.read_csv(path, dtype={"md5": str, "dhash": str})
        int_cols = CLASSES + ["n_regions", "width", "height"]
        df[int_cols] = df[int_cols].astype("Int64")
    else:
        df = make_splits(build_index())
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    root = get_data_root()
    df["image_path"] = [str(root / p) for p in df["rel_path"]]   # absolute path on THIS machine
    return df


# ---------------------------------------------------------------------------------------------
# 4. Images -> tensors
# ---------------------------------------------------------------------------------------------
def prepare_image(image, size=224):
    """Any PIL image -> RGB, resized to size x size (the whole photo is kept, slightly squashed)."""
    return image.convert("RGB").resize((size, size), Image.BILINEAR)


def load_image(path, size=224):
    """Open a photo file, apply its EXIF rotation, and return a size x size RGB PIL image."""
    with Image.open(path) as im:
        im.draft("RGB", (size, size))        # JPEG trick: decode at a smaller scale (much faster)
        return prepare_image(ImageOps.exif_transpose(im), size)


def to_tensor(image):
    """PIL RGB image (H, W, 3) with values 0..255 -> normalised float tensor (3, H, W)."""
    x = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


class DaclDataset(torch.utils.data.Dataset):
    """Gives (image tensor, target vector) pairs. Photos are read from disk one at a time.

    augment: False = none, True = random left-right flip,
             "strong" = flips both ways + small random brightness/contrast changes.
    """

    def __init__(self, frame, target_columns, image_size=224, augment=False):
        self.paths = frame["image_path"].tolist()
        self.targets = np.array(frame[target_columns], dtype=np.float32)   # (N, n_targets), own copy
        self.image_size = image_size
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = load_image(self.paths[i], self.image_size)
        if self.augment and torch.rand(1).item() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)          # mirror: a crack stays a crack
        if self.augment == "strong":
            if torch.rand(1).item() < 0.5:
                image = image.transpose(Image.FLIP_TOP_BOTTOM)      # upside down: still a crack
            factors = 0.8 + 0.4 * torch.rand(2)                     # brightness, contrast in [0.8, 1.2]
            image = ImageEnhance.Brightness(image).enhance(factors[0].item())
            image = ImageEnhance.Contrast(image).enhance(factors[1].item())
        return to_tensor(image), torch.from_numpy(self.targets[i])


def make_loader(frame, target_columns, batch_size=32, shuffle=False, augment=False,
                image_size=224, num_workers=4):
    """Wrap a DaclDataset in a DataLoader (batching, shuffling, parallel loading)."""
    dataset = DaclDataset(frame, target_columns, image_size, augment)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                                       num_workers=num_workers,
                                       persistent_workers=num_workers > 0)
