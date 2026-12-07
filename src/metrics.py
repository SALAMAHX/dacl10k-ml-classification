"""Evaluation metrics. Everything is dataset-level (counts summed over all images) unless stated otherwise.
  scores / bootstrap      IoU, precision, recall, F1 per class from per-image TP / FP / FN counts; paired image bootstrap of a difference
  ComponentMetrics        region-level detection: a label region (8-connected component of one class) is detected when coverage >= 50 %
                          and purity >= 50 %; the tolerant version uses a 2-px radius. False-positive region: predicted component with
                          tolerant purity < 50 %.
  Width                   crack centre-line recall / precision by local width (w = 2 * distance-to-background - 1 on the skeleton)
  Topo                    crack clDice (skeleton-based) and fragments per detected crack
  thresholds              per-class / global thresholds from probability histograms: tuned on the full val (optimistic) and cross-fitted
                          (tuned on a random half of the images, scored on the other half, 20 splits)"""
import numpy as np, cv2
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

SIZE_EDGES = np.array([0, .0005, .005, .05, np.inf]); SIZE_LABELS = ["< 0.05 %", "0.05-0.5 %", "0.5-5 %", ">= 5 %"]   # share of image area
W_EDGES = np.array([0, 2, 4, 8, 16, np.inf]); W_LABELS = ["1", "2-3", "4-7", "8-15", ">= 16"]                           # crack width, px at 640
TOLPX, NB = 2, 100                                                                                                      # tolerance, histogram bins


def scores(cnt):
    """cnt (N, C, 3) per-image TP / FP / FN -> IoU, precision, recall, F1 per class (C,)"""
    tp, fp, fn = cnt[..., 0].sum(0), cnt[..., 1].sum(0), cnt[..., 2].sum(0)
    return (tp / np.maximum(tp + fp + fn, 1), tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1), 2 * tp / np.maximum(2 * tp + fp + fn, 1))


def bootstrap(cnt_a, cnt_b, n=1000, seed=0):
    """Paired image bootstrap of (b - a): 95 % percentile intervals of the mean IoU over the classes of cnt and of channel 0 (Crack).
    For mIoU 7 pass cnt[:, DIDX] (channel 0 is still Crack)."""
    g = np.random.default_rng(seed); N = len(cnt_a); dm, dc = [], []
    for _ in range(n):
        ix = g.integers(0, N, N); ia, ib = scores(cnt_a[ix])[0], scores(cnt_b[ix])[0]; dm.append(ib.mean() - ia.mean()); dc.append(ib[0] - ia[0])
    return np.percentile(dm, [2.5, 97.5]), np.percentile(dc, [2.5, 97.5])


def pct_ci(lo, hi): return f"[{100 * lo:+.2f}, {100 * hi:+.2f}]"


class ComponentMetrics:
    COV_MIN, PUR_MIN = 0.5, 0.5
    COLS = ["name", "c", "area_frac", "area_px", "short_side_px", "touched", "coverage", "purity", "region_iou", "detected",
            "coverage_tol", "purity_tol", "detected_tol", "local_iou"]

    def __init__(self, pad=8, tol=TOLPX):
        self.pad, self.tol = pad, tol; self.rows = []; self.fp_rows = []; self.n_img = 0
        self.k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))

    def update(self, pred, gt, valid, name=""):
        """pred, gt: (C,H,W) bool; valid: (H,W) bool."""
        H, W = gt.shape[1:]; A = float(valid.sum()); self.n_img += 1
        for c in range(len(gt)):
            g = gt[c] & valid; p = pred[c] & valid
            if not g.any() and not p.any(): continue
            gd = cv2.dilate(g.astype(np.uint8), self.k).astype(bool); pd_ = cv2.dilate(p.astype(np.uint8), self.k).astype(bool)
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8), connectivity=8)
            area_p = st2[:, 4].astype(np.int64)
            on_gt = np.bincount(lab2[g], minlength=n2); on_gt_tol = np.bincount(lab2[gd], minlength=n2)
            n, lab, st, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), connectivity=8)
            if n > 1:
                covered = np.bincount(lab[p], minlength=n); covered_tol = np.bincount(lab[pd_], minlength=n)
                both = (lab > 0) & (lab2 > 0)
                pairs = np.unique(np.stack([lab[both], lab2[both]], 1), axis=0) if both.any() else np.zeros((0, 2), int)
                labd = cv2.dilate(lab.astype(np.float32), self.k).astype(np.int64)
                bt = (labd > 0) & (lab2 > 0)
                pairs_t = np.unique(np.stack([labd[bt], lab2[bt]], 1), axis=0) if bt.any() else np.zeros((0, 2), int)
                for j in range(1, n):
                    x0, y0, w, h, area = st[j]
                    Ks = pairs[pairs[:, 0] == j, 1]; Kt = pairs_t[pairs_t[:, 0] == j, 1]
                    cov, cov_t = covered[j] / area, covered_tol[j] / area
                    pur = on_gt[Ks].sum() / max(1, area_p[Ks].sum()) if len(Ks) else 0.0
                    pur_t = on_gt_tol[Kt].sum() / max(1, area_p[Kt].sum()) if len(Kt) else 0.0
                    reg_iou = covered[j] / max(1, area + area_p[Ks].sum() - covered[j])
                    X0, Y0, X1, Y1 = max(0, x0 - self.pad), max(0, y0 - self.pad), min(W, x0 + w + self.pad), min(H, y0 + h + self.pad)
                    gl, pl = g[Y0:Y1, X0:X1], p[Y0:Y1, X0:X1]
                    liou = float((gl & pl).sum()) / max(1, float((gl | pl).sum()))
                    self.rows.append((name, c, area / A, int(area), int(min(w, h)), cov > 0, cov, pur, reg_iou,
                                      (cov >= self.COV_MIN) and (pur >= self.PUR_MIN), cov_t, pur_t,
                                      (cov_t >= self.COV_MIN) and (pur_t >= self.PUR_MIN), liou))
            if n2 > 1:
                frac = on_gt_tol[1:] / np.maximum(1, area_p[1:])
                for k in np.where(frac < self.PUR_MIN)[0] + 1: self.fp_rows.append((name, c, area_p[k] / A))

    def size_table(self, classes, n_images):
        """regions detected (strict / 2-px tolerant), coverage, region IoU and false-positive regions per 100 images, per class and size bin"""
        import pandas as pd
        r = pd.DataFrame(self.rows, columns=self.COLS); r["cls"] = [classes[i] for i in r.c]
        r["bin"] = pd.cut(r.area_frac, SIZE_EDGES, labels=SIZE_LABELS, right=False)
        f = pd.DataFrame(self.fp_rows, columns=["name", "c", "area_frac"]); f["cls"] = [classes[i] for i in f.c]
        f["bin"] = pd.cut(f.area_frac, SIZE_EDGES, labels=SIZE_LABELS, right=False)
        t = r.groupby(["cls", "bin"], observed=False).agg(gt_regions=("coverage", "size"), detected=("detected", "mean"), detected_tol=("detected_tol", "mean"),
                                                          coverage=("coverage", "mean"), region_iou=("region_iou", "mean")).reset_index()
        t = t.merge(f.groupby(["cls", "bin"], observed=False).size().rename("fp_regions").reset_index(), on=["cls", "bin"], how="left")
        t["fp_regions_per_100_img"] = 100 * t.fp_regions / n_images
        return t


class Width:
    """Crack centre-line recall (by label width) and precision (by predicted width), 2-px tolerance; per label crack component:
    detected if >= 50 % of its centre line lies within 2 px of the prediction. scale = scoring grid / 640."""
    def __init__(self, scale=1):
        tol = int(round(TOLPX * scale)); self.edges = W_EDGES * scale
        self.k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1)); nb = len(W_LABELS)
        self.gt_n, self.gt_hit, self.gt_hit_tol, self.pr_n, self.pr_ok = (np.zeros(nb, np.int64) for _ in range(5)); self.comp = []

    def update(self, p, g):
        if g.any():
            sk = skeletonize(g); w = 2 * distance_transform_edt(g)[sk] - 1; b = np.digitize(w, self.edges) - 1
            pd_ = cv2.dilate(p.astype(np.uint8), self.k).astype(bool)
            self.gt_n += np.bincount(b, minlength=len(W_LABELS)); self.gt_hit += np.bincount(b[p[sk]], minlength=len(W_LABELS))
            self.gt_hit_tol += np.bincount(b[pd_[sk]], minlength=len(W_LABELS))
            n, lab = cv2.connectedComponents(g.astype(np.uint8), connectivity=8); ls = lab[sk]; hit = pd_[sk]
            for j in range(1, n):
                s = ls == j
                if s.sum() >= 5: self.comp.append((float(np.median(w[s])), int(s.sum()), float(hit[s].mean())))
        if p.any():
            sk = skeletonize(p); w = 2 * distance_transform_edt(p)[sk] - 1; b = np.digitize(w, self.edges) - 1
            gd = cv2.dilate(g.astype(np.uint8), self.k).astype(bool)
            self.pr_n += np.bincount(b, minlength=len(W_LABELS)); self.pr_ok += np.bincount(b[gd[sk]], minlength=len(W_LABELS))

    def thin_recall(self):
        """centre-line recall (2-px tolerance) of label cracks of width <= 3 px"""
        return self.gt_hit_tol[:2].sum() / max(self.gt_n[:2].sum(), 1)


class Topo:
    """Crack clDice = 2 Tprec Tsens / (Tprec + Tsens) over the split (Shit et al. 2021), and predicted fragments per detected label crack
    (components >= 20 px)."""
    MIN_CC = 20

    def __init__(self): self.s = dict(skp=0, skp_in=0, skg=0, skg_in=0); self.frag = []

    def update(self, p, g):
        s = self.s
        if not p.any() and not g.any(): return
        if p.any(): sp = skeletonize(p); s["skp"] += int(sp.sum()); s["skp_in"] += int((sp & g).sum())
        if g.any():
            sg = skeletonize(g); s["skg"] += int(sg.sum()); s["skg_in"] += int((sg & p).sum())
            ng, lg_, stg, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), connectivity=8)
            _, lp, _, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8), connectivity=8)
            for i in range(1, ng):
                if stg[i, cv2.CC_STAT_AREA] < self.MIN_CC: continue
                touch = np.unique(lp[(lg_ == i) & (lp > 0)])
                if len(touch): self.frag.append(len(touch))

    def result(self):
        s = self.s; tp = s["skp_in"] / max(s["skp"], 1); ts = s["skg_in"] / max(s["skg"], 1)
        return {"cldice": 2 * tp * ts / max(tp + ts, 1e-9), "fragments_per_detected_crack_mean": float(np.mean(self.frag)) if self.frag else None}


# ------------------------------------------------------------------ thresholds from probability histograms hist (N, C, 2, NB)
def curve(h):
    """h (C,2,NB) summed histograms [label, non-label] -> tp, fp, fn (C,NB) for thresholds k/NB (positive if p >= k/NB)"""
    pos = h[:, 0, ::-1].cumsum(1)[:, ::-1]; neg = h[:, 1, ::-1].cumsum(1)[:, ::-1]
    return pos, neg, h[:, 0].sum(1, keepdims=True) - pos


def iou_of(tp, fp, fn): return tp / np.maximum(tp + fp + fn, 1)


def tune(tp, fp, fn):
    """best threshold index per class and one global index (best mean IoU), searched over 0.01-0.99; classes without label pixels keep 0.50"""
    iou = iou_of(tp, fp, fn)[:, 1:]; kc = iou.argmax(1) + 1; kc[(tp[:, 0] + fn[:, 0]) == 0] = NB // 2
    return kc, int(iou.mean(0).argmax() + 1)


def thresholds(hist, splits=20, seed=0):
    C = hist.shape[1]; tp, fp, fn = curve(hist.sum(0)); k_cls, k_glob = tune(tp, fp, fn); r = np.arange(C); h5 = NB // 2
    g = np.random.default_rng(seed); N = len(hist); cf_c, cf_g, taus = [], [], []
    for _ in range(splits):
        perm = g.permutation(N); hv = [perm[:N // 2], perm[N // 2:]]; ac, ag = np.zeros((C, 3)), np.zeros((C, 3))
        for a, b in [(0, 1), (1, 0)]:
            kc, kg = tune(*curve(hist[hv[a]].sum(0))); tb, fb, nb = curve(hist[hv[b]].sum(0)); taus.append(kc / NB)
            ac += np.stack([tb[r, kc], fb[r, kc], nb[r, kc]], 1); ag += np.stack([tb[:, kg], fb[:, kg], nb[:, kg]], 1)
        cf_c.append(iou_of(*ac.T)); cf_g.append(iou_of(*ag.T))
    taus = np.array(taus)
    return dict(curves=(tp, fp, fn), iou05=iou_of(tp[:, h5], fp[:, h5], fn[:, h5]), P05=tp[:, h5] / np.maximum(tp[:, h5] + fp[:, h5], 1),
                R05=tp[:, h5] / np.maximum(tp[:, h5] + fn[:, h5], 1), k_cls=k_cls, k_glob=k_glob, oracle=iou_of(tp[r, k_cls], fp[r, k_cls], fn[r, k_cls]),
                cf_cls=np.array(cf_c), cf_glob=np.array(cf_g), tau_min=taus.min(0), tau_max=taus.max(0))


def counts05(hist):
    """per-image TP / FP / FN at threshold 0.5 from the histograms: (N, C, 3)"""
    pos = hist[:, :, 0, NB // 2:].sum(-1); neg = hist[:, :, 1, NB // 2:].sum(-1)
    return np.stack([pos, neg, hist[:, :, 0].sum(-1) - pos], -1)
