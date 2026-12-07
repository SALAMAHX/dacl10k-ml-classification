"""Inference-only test: does a higher input resolution or tiled inference recover thin cracks and small defects? (negative result)

  python scripts/inference_resolution.py [--keys dinov2_ep80] [--out results/inference_resolution]

Conditions (source pixels from the original image, squashed to a square as in training; INTER_AREA when shrinking, INTER_LINEAR when enlarging):
  whole640 (the training scale, reference) | whole960 | whole1280 | tiles1280 (640 tiles, stride 320, Hann-window blending) | fuse (mean of
  whole640 and tiles1280). Scored on two label grids rasterised from the original polygons: 1280 x 1280 and 640 x 640 (probabilities resized
  bilinearly / by area), threshold 0.5. Endpoints: mIoU 19 / 7, per-class IoU / precision / recall, thin-crack recall (<= 3 px), crack
  clDice, region detection by size, seconds per image; paired image bootstrap of each condition minus whole640."""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch, torch.nn.functional as F, cv2
from src import data as D
from src.evaluation import checkpoints, load_entry
from src.metrics import ComponentMetrics, Width, Topo, scores, bootstrap, W_LABELS
from src.paths import RAW

CL, TIDX, NCL = D.CLASSES, D.DIDX, D.NC
CONDS, GRIDS, TILE, STRIDE = ["whole640", "whole960", "whole1280", "tiles1280", "fuse"], [1280, 640], 640, 320


def resize(img, s): return cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA if min(img.shape[:2]) >= s else cv2.INTER_LINEAR)


def to_grid(p, s):
    if p.shape[-1] == s: return p
    return F.interpolate(p, size=(s, s), mode="bilinear", align_corners=False) if p.shape[-1] < s else F.interpolate(p, size=(s, s), mode="area")


@torch.no_grad()
def prob(net, x_u8, dev):
    x = D.prep(torch.from_numpy(x_u8).to(dev)).contiguous(memory_format=torch.channels_last)
    with torch.autocast(dev, dtype=torch.bfloat16): return torch.sigmoid(net(x).float())


def tiles(net, img, dev):
    S = img.shape[0]; pos = list(range(0, S - TILE + 1, STRIDE)); w = torch.hann_window(TILE + 2, periodic=False, device=dev)[1:-1]
    win = (w[:, None] * w[None, :]).clamp_min(1e-3); pr = prob(net, np.stack([img[y:y + TILE, x:x + TILE] for y in pos for x in pos]), dev)
    acc = torch.zeros(NCL, S, S, device=dev); ws = torch.zeros(1, S, S, device=dev)
    for k, (y, x) in enumerate((y, x) for y in pos for x in pos): acc[:, y:y + TILE, x:x + TILE] += pr[k] * win; ws[:, y:y + TILE, x:x + TILE] += win
    return (acc / ws)[None]


class Acc:
    def __init__(self, n, scale): self.cnt = np.zeros((n, NCL, 3), np.int64); self.topo = Topo(); self.wd = Width(scale); self.cm = ComponentMetrics(pad=int(8 * scale), tol=int(round(2 * scale)))

    def update(self, k, p, y):
        pb = p >= .5; self.cnt[k] = torch.stack([(pb & y).sum((1, 2)), (pb & ~y).sum((1, 2)), (~pb & y).sum((1, 2))], -1).cpu().numpy()
        pc, yc = pb.cpu().numpy(), y.cpu().numpy(); self.cm.update(pc, yc, np.ones(pc.shape[1:], bool), name=str(k)); self.wd.update(pc[0], yc[0]); self.topo.update(pc[0], yc[0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keys", default="dinov2_ep80"); ap.add_argument("--n", type=int); ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "results" / "inference_resolution")); ap.add_argument("--checkpoints", default=str(ROOT / "configs" / "checkpoints.yaml"), help="checkpoint list (YAML)"); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); dev = a.device
    _, msk640, names = D.load("validation", n=a.n)
    recs = sorted([r for r in json.load(open(RAW / "samples.json"))["samples"] if r["tags"][0] == "validation"], key=lambda r: Path(r["filepath"]).stem)[:len(names)]
    assert [Path(r["filepath"]).stem for r in recs] == names, "samples.json order != cache order"; N = len(recs)
    models = {k: (e["label"], load_entry(e, dev)[0]) for k, e in checkpoints(a.keys.split(","), a.checkpoints).items()}
    acc = {(k, c, g): Acc(N, g / 640) for k in models for c in CONDS for g in GRIDS}; secs = {(k, c): 0.0 for k in models for c in CONDS}
    for i, r in enumerate(recs):
        src = cv2.imread(str(RAW / r["filepath"]), cv2.IMREAD_COLOR)[:, :, ::-1]
        y1280 = torch.from_numpy(D.raster(D.polygons(r), 1280, 1280)).to(dev); y1280 = torch.stack([(y1280 >> t) & 1 for t in range(NCL)]).bool()
        y640 = D.unpack(msk640[i:i + 1].to(dev))[0][0] > .5
        ims = {640: cv2.resize(src, (640, 640), interpolation=cv2.INTER_AREA), 960: resize(src, 960), 1280: resize(src, 1280)}
        for k, (_, net) in models.items():
            pr = {}
            for c, s in [("whole640", 640), ("whole960", 960), ("whole1280", 1280)]:
                t0 = time.perf_counter(); pr[c] = prob(net, np.ascontiguousarray(ims[s])[None], dev); dev == "cuda" and torch.cuda.synchronize(); secs[(k, c)] += time.perf_counter() - t0
            t0 = time.perf_counter(); pr["tiles1280"] = tiles(net, np.ascontiguousarray(ims[1280]), dev); dev == "cuda" and torch.cuda.synchronize(); secs[(k, "tiles1280")] += time.perf_counter() - t0
            pr["fuse"] = (to_grid(pr["whole640"], 1280) + pr["tiles1280"]) / 2; secs[(k, "fuse")] = secs[(k, "whole640")] + secs[(k, "tiles1280")]
            for c in CONDS:
                for g, y in [(1280, y1280), (640, y640)]: acc[(k, c, g)].update(i, to_grid(pr[c], g)[0], y)
        if i % 50 == 0: print(f"{i}/{N}", flush=True)
    rows, wrows, srows, boots = [], [], [], []
    for k, (name, _) in models.items():
        for c in CONDS:
            for g in GRIDS:
                ac = acc[(k, c, g)]; iou, P, R, _ = scores(ac.cnt); wd = ac.wd
                rows.append({"model": name, "condition": c, "grid": g, "miou19": iou.mean(), "miou7": iou[TIDX].mean(), **{f"iou_{x}": iou[j] for j, x in enumerate(CL)},
                             **{f"precision_{x}": P[j] for j, x in enumerate(CL)}, **{f"recall_{x}": R[j] for j, x in enumerate(CL)},
                             "crack_cldice": ac.topo.result()["cldice"], "thin_crack_recall_2px": wd.thin_recall(), "s_per_image": secs[(k, c)] / N})
                wrows += [{"model": name, "condition": c, "grid": g, "width_px_640": lab, "gt_centreline_px": int(wd.gt_n[j]),
                           "recall_2px": wd.gt_hit_tol[j] / max(wd.gt_n[j], 1), "precision_2px": wd.pr_ok[j] / max(wd.pr_n[j], 1)} for j, lab in enumerate(W_LABELS)]
                t_ = ac.cm.size_table(CL, N); t_.insert(0, "grid", g); t_.insert(0, "condition", c); t_.insert(0, "model", name); srows.append(t_)
                if c != "whole640":
                    b0 = acc[(k, "whole640", g)].cnt; (lo, hi), (clo, chi) = bootstrap(b0, ac.cnt); (lo7, hi7), _ = bootstrap(b0[:, TIDX], ac.cnt[:, TIDX]); d = iou - scores(b0)[0]
                    boots.append({"model": name, "condition": c, "grid": g, "d_miou19": d.mean(), "ci19_lo": lo, "ci19_hi": hi, "d_miou7": d[TIDX].mean(),
                                  "ci7_lo": lo7, "ci7_hi": hi7, "d_crack": d[0], "crack_ci_lo": clo, "crack_ci_hi": chi})
    pd.DataFrame(rows).round(5).to_csv(out / "per_condition.csv", index=False); pd.DataFrame(wrows).round(5).to_csv(out / "crack_width.csv", index=False)
    pd.concat(srows).round(5).to_csv(out / "size_detection.csv", index=False); pd.DataFrame(boots).round(5).to_csv(out / "bootstrap_vs_whole640.csv", index=False)
    print("written", out)


if __name__ == "__main__":
    main()
