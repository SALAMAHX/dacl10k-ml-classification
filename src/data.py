"""DACL10K data: class list, polygon rasteriser, the 640 x 640 cache, and the training augmentations.

Cache format (scripts/prepare_data.py): per split, {split}_img.npy uint8 (N,640,640,3) and {split}_t32.npy int32 (N,640,640) with
bit i = CLASSES[i] (all 19 classes, overlaps kept) and bit 24 = valid pixel; {split}_names.csv lists the images in array order.
Splits: "train" = the 6,935 official training images, "validation" = the 975 official validation images (all results are on this split)."""
import json, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F, cv2
from .paths import CACHE

CLASSES = ['Crack', 'ACrack', 'Wetspot', 'Efflorescence', 'Rust', 'Rockpocket', 'Hollowareas', 'Cavity', 'Spalling', 'Graffiti',
           'Weathering', 'Restformwork', 'ExposedRebars', 'Bearing', 'EJoint', 'Drainage', 'PEquipment', 'JTape', 'WConccor']
DEFECTS = ['Crack', 'ACrack', 'Efflorescence', 'Rust', 'Cavity', 'Spalling', 'ExposedRebars']   # the 7 defect classes (mIoU 7)
DIDX = [CLASSES.index(c) for c in DEFECTS]
NC, VALID_BIT, SIZE = len(CLASSES), 24, 640
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def raster(polys, w, h):
    """dacl10k polygons (normalised coordinates) -> int32 bitmask (h, w), bit i = CLASSES[i]."""
    m = np.zeros((h, w), np.int32)
    for p in polys:
        c = np.zeros((h, w), np.uint8)
        for ring in p["points"]:
            cv2.fillPoly(c, [np.round(np.array(ring) * [w, h]).astype(np.int32)], 1)
        m |= (c.astype(np.int32) << CLASSES.index(p["label"]))
    return m


def polygons(rec):
    return rec["semseg_ground_truth_filled"]["polylines"] if rec.get("semseg_ground_truth_filled") else []


def load(split, n=None, mmap=True, cache=None):
    """-> images uint8 (N,640,640,3), packed masks int32 (N,640,640), names. n = first n images only (tests).
    mmap=True reads the full split from the memory-mapped files on demand (the train cache is ~20 GB)."""
    d = Path(cache or CACHE); names = list(pd.read_csv(d / f"{split}_names.csv").name)
    I = np.load(d / f"{split}_img.npy", mmap_mode="r"); M = np.load(d / f"{split}_t32.npy", mmap_mode="r")
    if mmap and not n:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning); return torch.from_numpy(I), torch.from_numpy(M), names   # read-only views
    k = n or len(names)
    return torch.from_numpy(np.ascontiguousarray(I[:k])), torch.from_numpy(np.ascontiguousarray(M[:k])), names[:k]


def unpack(m):
    """packed int32 (B,H,W) -> labels (B,19,H,W) float {0,1}, valid (B,1,H,W) float"""
    sh = torch.arange(NC, device=m.device, dtype=m.dtype).view(1, NC, 1, 1)
    return ((m[:, None] >> sh) & 1).float(), ((m[:, None] >> VALID_BIT) & 1).float()


def prep(img_u8):
    """uint8 (B,H,W,3) -> ImageNet-normalised float (B,3,H,W)"""
    x = img_u8.permute(0, 3, 1, 2).float() / 255
    return (x - MEAN.to(x.device)) / STD.to(x.device)


# ------------------------------------------------------------------ augmentation (all draws from the generator g)
def flip(img_u8, m, g):
    """Random horizontal flip, p 0.5 (the published recipe, used for the DINOv2-L/14 + UPerNet reproduction). Returns x, y, v."""
    x = img_u8.permute(0, 3, 1, 2).float() / 255; y, v = unpack(m)
    f = torch.rand(len(x), device=x.device, generator=g) < .5
    x[f], y[f], v[f] = x[f].flip(-1), y[f].flip(-1), v[f].flip(-1)
    return (x - MEAN.to(x.device)) / STD.to(x.device), y, v


def zoom_flip_color(img_u8, m, g):
    """Random zoom-in crop (side 50-100 % of the image, aspect jitter exp(U(-0.25, 0.25))), horizontal flip p 0.5, brightness / contrast /
    saturation x U(0.75, 1.25). Used by the SegFormer-B2, U-Net and DeepLabV3+ benchmark runs and by both cropping-study arms (see README)."""
    B, dev, S = img_u8.shape[0], img_u8.device, img_u8.shape[1]
    x = img_u8.permute(0, 3, 1, 2).float() / 255; y, v = unpack(m)
    U = lambda a, b: torch.rand(B, device=dev, generator=g) * (b - a) + a
    side = torch.full((B,), float(S), device=dev)
    f = U(0.5, 1.0); r = torch.exp(U(-.25, .25))
    cw = (side * f * r.sqrt()).clamp(max=S); ch = (side * f / r.sqrt()).clamp(max=S)
    cx = U(0, 1) * (S - cw) + cw / 2; cy = U(0, 1) * (S - ch) + ch / 2
    fl = (torch.rand(B, device=dev, generator=g) < .5).float() * 2 - 1
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = cw / S * fl; th[:, 0, 2] = 2 * cx / S - 1; th[:, 1, 1] = ch / S; th[:, 1, 2] = 2 * cy / S - 1
    grid = F.affine_grid(th, (B, 3, S, S), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    v = F.grid_sample(v, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    b, c, s = U(.75, 1.25).view(B, 1, 1, 1), U(.75, 1.25).view(B, 1, 1, 1), U(.75, 1.25).view(B, 1, 1, 1)
    x = x * b; mu = x.mean((1, 2, 3), keepdim=True); x = (x - mu) * c + mu
    gr = x.mean(1, keepdim=True); x = ((x - gr) * s + gr).clamp(0, 1)
    return (x - MEAN.to(dev)) / STD.to(dev), y, v


AUGMENT = {"flip": flip, "zoom_flip_color": zoom_flip_color}


def cutmix(x, y, v, g, p=0.5):
    """CutMix (Yun et al. 2019) with probability p per batch: a box (area fraction ~ U(0, 1)) is pasted from the batch rolled by one,
    image, all label channels and the valid map. p = 0 draws no random numbers."""
    if p <= 0 or float(torch.rand((), device=x.device, generator=g)) >= p: return x, y, v
    B, _, H, W = x.shape; lam = float(torch.rand((), device=x.device, generator=g)); r = (1 - lam) ** 0.5
    ch, cw = int(H * r), int(W * r); cy, cx = (torch.rand(2, device=x.device, generator=g) * torch.tensor([H, W], device=x.device)).long().tolist()
    y0, y1, x0, x1 = max(cy - ch // 2, 0), min(cy + ch // 2, H), max(cx - cw // 2, 0), min(cx + cw // 2, W)
    x, y, v = x.clone(), y.clone(), v.clone()
    for t in (x, y, v): t[:, :, y0:y1, x0:x1] = t.roll(1, 0)[:, :, y0:y1, x0:x1]
    return x, y, v


class NativeCrops:
    """Native-resolution crops (the cropping study). With probability p a sample is replaced by a crop of its ORIGINAL image: zoom
    z ~ log-U(1, 3), window = 1/z of the image width and height, resized to 640 x 640 with INTER_AREA, labels re-rasterised from the polygons.
    With probability p_defect the window is centred on a small defect (a defect-class polygon with bounding-box area < 0.5 % of the image) or
    a crack polygon; otherwise it is placed uniformly at random. p_defect = 0 is the random-crop control (same draws, uniform positions)."""
    def __init__(self, names, raw, size=SIZE, small=0.005, threads=8):
        recs = {Path(r["filepath"]).stem: r for r in json.load(open(Path(raw) / "samples.json"))["samples"] if r["tags"][0] == "train"}
        self.raw, self.S, self.recs = Path(raw), size, [recs[n] for n in names]; self.pool = ThreadPoolExecutor(threads); self.cand = []
        for r in self.recs:
            c = []
            for p in polygons(r):
                if p["label"] not in DEFECTS: continue
                pts = np.concatenate([np.array(ring, float) for ring in p["points"]]); lo, hi = pts.min(0), pts.max(0)
                if p["label"] == "Crack" or np.prod(hi - lo) < small: c.append((lo + hi) / 2)
            self.cand.append(np.array(c).reshape(-1, 2))

    def _one(self, i, z, u, centre):
        r = self.recs[i]; im = cv2.imread(str(self.raw / r["filepath"]), cv2.IMREAD_COLOR)[:, :, ::-1]; H, W = im.shape[:2]; d = 1 / z
        cx, cy = centre if centre is not None else (u[0] * (1 - d) + d / 2, u[1] * (1 - d) + d / 2)
        x0, y0 = float(np.clip(cx - d / 2, 0, 1 - d)), float(np.clip(cy - d / 2, 0, 1 - d))
        px0, py0, px1, py1 = int(round(x0 * W)), int(round(y0 * H)), int(round((x0 + d) * W)), int(round((y0 + d) * H))
        img = cv2.resize(im[py0:py1, px0:px1], (self.S, self.S), interpolation=cv2.INTER_AREA)
        polys = [{"label": p["label"], "points": [((np.array(ring, float) - [x0, y0]) / d).tolist() for ring in p["points"]]} for p in polygons(r)]
        return np.ascontiguousarray(img), raster(polys, self.S, self.S) | (1 << VALID_BIT)

    def replace(self, ix, bi, bm, g, p=0.5, p_defect=0.5):
        """ix: dataset indices of the batch; bi uint8 (B,640,640,3), bm int32 (B,640,640). Returns new tensors; g is a CPU generator."""
        B = len(ix); r = torch.rand(B, 5, generator=g).numpy(); jobs = []
        for b in range(B):
            if r[b, 0] >= p: continue
            i = int(ix[b]); z = float(np.exp(r[b, 1] * np.log(3))); cand = self.cand[i]
            centre = tuple(cand[int(r[b, 3] * len(cand)) % len(cand)]) if (len(cand) and r[b, 2] < p_defect) else None
            jobs.append((b, self.pool.submit(self._one, i, z, (r[b, 3], r[b, 4]), centre)))
        if not jobs: return bi, bm
        bi, bm = bi.clone(), bm.clone()
        for b, f in jobs:
            im, m = f.result(); bi[b] = torch.from_numpy(im).to(bi.device); bm[b] = torch.from_numpy(m).to(bm.device)
        return bi, bm
