"""Train one model on all 19 DACL10K classes (official train split) and validate on the official validation split after every epoch.

  python scripts/train.py --config configs/benchmark/dinov2_l_upernet.yaml
  python scripts/train.py --config configs/benchmark/dinov2_l_upernet.yaml --resume          # continue an interrupted run
  python scripts/train.py --config configs/benchmark/unet_r50.yaml --n_train 32 --n_val 8 --epochs 1 --max_steps 2 --name smoke   # quick check

A YAML config sets the defaults of the flags below; flags on the command line override it. Output: $DACL_RUNS/<name>_s<seed>/ with
config.json, metrics.csv (per-epoch loss, mIoU 19 / 7 and per-class IoU / precision / recall), ckpt/latest.pt (last epoch, with the
optimizer state for --resume) and, with --save_best 1, ckpt/best.pt (highest validation mIoU 19; selected on the validation split).
Recipe: AdamW (betas 0.9 / 0.999; weight decay on weights only), decoder LR = dec_lr_factor x encoder LR, linear warm-up from
warmup_start x LR then cosine decay to 0, gradient clipping 1.0, bf16 autocast, BCE + soft Dice, batch bs x accum."""
import argparse, csv, json, os, sys, time, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, yaml
from src import data as D, models as M
from src.losses import bce, bce_dice
from src.paths import RUNS, RAW


def args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config"); ap.add_argument("--name", default="run"); ap.add_argument("--model", default="dinov2_l_upernet", choices=list(M.DEFAULT_LR))
    ap.add_argument("--aug", default="flip", choices=list(D.AUGMENT), help="flip | zoom_flip_color (src/data.py)")
    ap.add_argument("--crops", default="none", choices=["none", "defect", "random"], help="native-resolution crops (cropping study)")
    ap.add_argument("--cutmix", type=float, default=0.5); ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None, help="encoder learning rate (default: per model, src/models.py)")
    ap.add_argument("--dec_lr_factor", type=float, default=10.0); ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1500, help="warm-up optimizer steps"); ap.add_argument("--warmup_start", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--init", default=None, help="checkpoint to start from (weights only); relative to $DACL_RUNS")
    ap.add_argument("--save_best", type=int, default=1); ap.add_argument("--min_delta", type=float, default=0.0); ap.add_argument("--eval_bs", type=int, default=4)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--device", default="cuda"); ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--n_train", type=int, default=None, help="first n training images only (tests)"); ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=0, help="stop each epoch after this many optimizer steps (tests)")
    pre, _ = ap.parse_known_args()
    if pre.config:
        cfg = yaml.safe_load(open(pre.config)) or {}; bad = set(cfg) - {a.dest for a in ap._actions}
        if bad: sys.exit(f"unknown keys in {pre.config}: {sorted(bad)}")
        ap.set_defaults(**cfg)
    a = ap.parse_args(); a.lr = a.lr or M.DEFAULT_LR[a.model]; return a


def lr_factor(step, total, warm, start):
    if step < warm: return start + (1 - start) * step / warm
    return 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, total - warm)))


@torch.no_grad()
def validate(model, img, msk, bs, dev):
    """dataset-level IoU / precision / recall per class at 0.5 over valid pixels, and the validation loss"""
    model.eval(); tp = fp = fn = 0; tl = n = 0.0
    for i in range(0, len(img), bs):
        x = D.prep(img[i:i + bs].to(dev)); y, v = D.unpack(msk[i:i + bs].to(dev))
        with torch.autocast(dev, dtype=torch.bfloat16): lg = model(x.contiguous(memory_format=torch.channels_last))
        tl += float(bce_dice(lg, y, v)) * len(x); n += len(x)
        q = torch.sigmoid(lg.float()) >= .5; t = y > .5; m = (v > .5).expand_as(t)
        tp = tp + (q & t & m).sum((0, 2, 3)).double(); fp = fp + (q & ~t & m).sum((0, 2, 3)).double(); fn = fn + (~q & t & m).sum((0, 2, 3)).double()
    e = 1e-9; iou = (tp / (tp + fp + fn + e)).cpu().numpy()
    return {"iou": iou, "precision": (tp / (tp + fp + e)).cpu().numpy(), "recall": (tp / (tp + fn + e)).cpu().numpy(), "val_loss": tl / n}


def main():
    a = args(); dev = a.device; run = RUNS / f"{a.name}_s{a.seed}"
    if a.resume: assert (run / "ckpt" / "latest.pt").exists(), f"nothing to resume in {run}"
    else: run.mkdir(parents=True, exist_ok=False); (run / "ckpt").mkdir()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed); torch.backends.cudnn.benchmark = True
    img, msk, names = D.load("train", n=a.n_train); vimg, vmsk, _ = D.load("validation", n=a.n_val)
    model = M.build(a.model, pretrained=bool(a.pretrained)).to(dev).to(memory_format=torch.channels_last)
    if a.init and not a.resume:
        init = Path(a.init) if Path(a.init).is_absolute() else RUNS / a.init
        model.load_state_dict(torch.load(init, map_location=dev, weights_only=False)["model"]); print("initialised from", init, flush=True)
    enc, dec = model.param_groups()
    groups = lambda ps, lr: [{"params": [p for p in ps if p.ndim > 1], "weight_decay": a.wd, "base_lr": lr},
                             {"params": [p for p in ps if p.ndim <= 1], "weight_decay": 0.0, "base_lr": lr}]
    opt = torch.optim.AdamW(groups(enc, a.lr) + groups(dec, a.lr * a.dec_lr_factor), lr=a.lr, betas=(0.9, 0.999))
    steps = len(img) // (a.bs * a.accum); total = a.epochs * steps
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed); pg = torch.Generator(); pg.manual_seed(a.seed)
    cg = torch.Generator(); cg.manual_seed(a.seed + 3000)                                   # crop draws: own generator
    crops = D.NativeCrops(names, RAW) if a.crops != "none" else None; p_def = 0.5 if a.crops == "defect" else 0.0
    ep0, best, gstep = 0, -1.0, 0
    if a.resume:
        ck = torch.load(run / "ckpt" / "latest.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); ep0, best, gstep = ck["epoch"], ck["best"], ck["gstep"]
        gen.set_state(ck["gen"].cpu()); pg.set_state(ck["pg"].cpu()); cg.set_state(ck["cg"].cpu()); print(f"resumed after epoch {ep0}", flush=True)
    else:
        json.dump({"args": vars(a), "n_train": len(img), "n_val": len(vimg), "steps_per_epoch": steps, "classes": D.CLASSES, "torch": torch.__version__},
                  open(run / "config.json", "w"), indent=1)
    cols = ["epoch", "train_loss", "val_loss", "miou", "miou7", "lr", "epoch_s"] + [f"{m}_{c}" for m in ("iou", "precision", "recall") for c in D.CLASSES]
    if not (run / "metrics.csv").exists(): csv.writer(open(run / "metrics.csv", "w", newline="")).writerow(cols)
    print(f"run={run} model={a.model} train={len(img)} val={len(vimg)} steps/epoch={steps}", flush=True)
    for ep in range(ep0, a.epochs):
        model.train(); t0 = time.time(); perm = torch.randperm(len(img), generator=pg); tl = torch.zeros((), device=dev)
        for it in range(min(steps, a.max_steps) if a.max_steps else steps):
            f = lr_factor(gstep, total, a.warmup, a.warmup_start)
            for g_ in opt.param_groups: g_["lr"] = g_["base_lr"] * f
            opt.zero_grad(set_to_none=True)
            for k in range(a.accum):
                ix = perm[(it * a.accum + k) * a.bs:(it * a.accum + k + 1) * a.bs]; bi, bm = img[ix], msk[ix]
                if crops is not None: bi, bm = crops.replace(ix, bi, bm, cg, p_defect=p_def)
                x, y, v = D.AUGMENT[a.aug](bi.to(dev, non_blocking=True), bm.to(dev, non_blocking=True), gen)
                x, y, v = D.cutmix(x, y, v, gen, a.cutmix)
                with torch.autocast(dev, dtype=torch.bfloat16): lg = model(x.contiguous(memory_format=torch.channels_last))
                loss = bce_dice(lg, y, v) / a.accum; loss.backward(); tl += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); gstep += 1
        r = validate(model, vimg, vmsk, a.eval_bs, dev); miou = float(r["iou"].mean())
        row = {"epoch": ep + 1, "train_loss": tl.item() / steps, "val_loss": r["val_loss"], "miou": miou, "miou7": float(r["iou"][D.DIDX].mean()),
               "lr": opt.param_groups[0]["lr"], "epoch_s": time.time() - t0, **{f"{m}_{c}": r[m][j] for m in ("iou", "precision", "recall") for j, c in enumerate(D.CLASSES)}}
        csv.writer(open(run / "metrics.csv", "a", newline="")).writerow([row[c] for c in cols])
        improved = miou > best + a.min_delta
        if improved:
            best = miou
            if a.save_best: torch.save({"model": model.state_dict(), "epoch": ep + 1, "miou": miou}, run / "ckpt" / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "best": best, "gstep": gstep,
                    "gen": gen.get_state(), "pg": pg.get_state(), "cg": cg.get_state()}, run / "ckpt" / "latest.tmp")
        os.replace(run / "ckpt" / "latest.tmp", run / "ckpt" / "latest.pt")
        print(f"epoch {ep + 1:3d} loss {row['train_loss']:.4f} val_loss {row['val_loss']:.4f} mIoU19 {miou:.4f} mIoU7 {row['miou7']:.4f} "
              f"{'*' if improved else ' '} {row['epoch_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
