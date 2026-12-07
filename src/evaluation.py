"""Inference on the 640 x 640 validation cache, shared by the evaluation scripts, and the checkpoint list (configs/checkpoints.yaml)."""
from pathlib import Path
import numpy as np, torch, yaml
from . import data as D, models as M
from .metrics import ComponentMetrics, Width, Topo, NB, TOLPX
from .paths import ROOT, RUNS


def checkpoints(keys=None, file=ROOT / "configs" / "checkpoints.yaml"):
    """-> {key: {label, model, path}}; paths in the file are relative to $DACL_RUNS unless absolute."""
    cfg = yaml.safe_load(open(file)); out = {}
    for k, e in cfg.items():
        if keys and k not in keys: continue
        p = Path(e["path"]); out[k] = {**e, "path": p if p.is_absolute() else RUNS / p}
    return out


@torch.no_grad()
def infer(net, img, msk, bs=4, dev="cuda", topo=False):
    """One pass (bf16) over the cache at threshold 0.5. Returns a dict with
      cnt   (N,19,3) per-image TP / FP / FN over valid pixels       hist  (N,19,2,NB) probability histograms [label, non-label]
      cm    ComponentMetrics (19 classes)                           width Width (Crack)
      conf  (19,20) missed label pixels of class a predicted as class b (column 19: predicted as no class)
      topo  Topo (Crack clDice, fragments) if topo=True"""
    N, C = len(img), D.NC; cnt = np.zeros((N, C, 3), np.int64); hist = np.zeros((N, C, 2, NB), np.int64); conf = np.zeros((C, C + 1), np.int64)
    cm, wd, tp_ = ComponentMetrics(pad=8, tol=TOLPX), Width(), Topo() if topo else None
    for i in range(0, N, bs):
        x = D.prep(img[i:i + bs].to(dev)); y, v = D.unpack(msk[i:i + bs].to(dev)); B = len(x)
        with torch.autocast(dev, dtype=torch.bfloat16): lg = net(x.contiguous(memory_format=torch.channels_last)).float()
        m = (v > .5).expand_as(y); p = (lg >= 0) & m; t = (y > .5) & m
        cnt[i:i + B] = torch.stack([(p & t).sum((2, 3)), (p & ~t).sum((2, 3)), (~p & t).sum((2, 3))], -1).cpu().numpy()
        miss = (t & ~p).float(); conf[:, :C] += torch.einsum("bahw,bchw->ac", miss, p.float()).long().cpu().numpy()
        conf[:, C] += (miss * (~p.any(1, keepdim=True)).float()).sum((0, 2, 3)).long().cpu().numpy()
        k = (torch.sigmoid(lg) * NB).long().clamp_(0, NB - 1)
        key = ((torch.arange(B, device=k.device).view(B, 1, 1, 1) * C + torch.arange(C, device=k.device).view(1, C, 1, 1)) * 2 + (~t).long()) * NB + k
        hist[i:i + B] = torch.bincount(key[m], minlength=B * C * 2 * NB).view(B, C, 2, NB).cpu().numpy()
        pc, tc, vc = p.cpu().numpy(), t.cpu().numpy(), (v[:, 0] > .5).cpu().numpy()
        for b in range(B):
            cm.update(pc[b], tc[b], vc[b], name=str(i + b)); wd.update(pc[b, 0], tc[b, 0])
            if tp_ is not None: tp_.update(pc[b, 0], tc[b, 0])
    return dict(cnt=cnt, hist=hist, cm=cm, width=wd, conf=conf, topo=tp_)


@torch.no_grad()
def histograms(net, img, msk, dev="cuda", flip=False, bs=4):
    """probability histograms (N,19,2,NB); flip=True averages the probabilities of the image and its horizontal mirror (flip TTA)"""
    N, C = len(img), D.NC; hist = np.zeros((N, C, 2, NB), np.int64)
    for i in range(0, N, bs):
        x = D.prep(img[i:i + bs].to(dev)).contiguous(memory_format=torch.channels_last); y, v = D.unpack(msk[i:i + bs].to(dev)); B = len(x)
        with torch.autocast(dev, dtype=torch.bfloat16):
            p = torch.sigmoid(net(x).float())
            if flip: p = (p + torch.sigmoid(net(torch.flip(x, [3])).float()).flip(3)) / 2
        m = (v > .5).expand_as(y); t = (y > .5) & m; k = (p * NB).long().clamp_(0, NB - 1)
        key = ((torch.arange(B, device=dev).view(B, 1, 1, 1) * C + torch.arange(C, device=dev).view(1, C, 1, 1)) * 2 + (~t).long()) * NB + k
        hist[i:i + B] = torch.bincount(key[m], minlength=B * C * 2 * NB).view(B, C, 2, NB).cpu().numpy()
    return hist


def load_entry(e, dev="cuda"):
    """model of a checkpoints.yaml entry and the epoch stored in the checkpoint"""
    ck = torch.load(e["path"], map_location="cpu", weights_only=False); net = M.build(e["model"], pretrained=False)
    net.load_state_dict(ck["model"]); ep = int(ck.get("epoch", -1)); del ck
    return net.to(dev).eval().to(memory_format=torch.channels_last), ep
