"""Train one segmentation model per config. Sigmoid per class: labels may overlap on a pixel.

Usage (from the project folder):
    .venv/bin/python -m src.seg_train configs/seg_segformer_b1.json [more configs ...]

Each run writes, inside results/:
    checkpoints/<name>.pt         best model (chosen by validation mIoU)
    logs/<name>.log               the printed training log
    logs/<name>_history.csv       loss / mIoU for every epoch
    metrics/<name>_summary.json   config, best epoch, timing, parameter count
The test set is never touched here.
"""
import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

from src.data.dataset import CLASSES, RESULTS, load_table
from src.models.utils import count_parameters
from src.data.segmentation import SegDataset, subset_stems
from src.evaluation.metrics import SegmentationMetrics
from src.training.utils import get_device, set_seed


class SegLoss(torch.nn.Module):
    """Weighted sum of multi-label losses. Dice and BCE are the original recipe; the others are opt-in
    (weight 0 = off): Tversky (alpha weighs false positives, beta false negatives, so beta > alpha favours
    recall), Lovasz (a direct surrogate for IoU) and focal (down-weights easy pixels)."""

    def __init__(self, dice_weight=1.0, bce_weight=0.0, tversky_weight=0.0, tversky_alpha=0.3,
                 tversky_beta=0.7, lovasz_weight=0.0, focal_weight=0.0):
        super().__init__()
        self.weights = {"dice": dice_weight, "bce": bce_weight, "tversky": tversky_weight,
                        "lovasz": lovasz_weight, "focal": focal_weight}
        self.terms = torch.nn.ModuleDict()
        if dice_weight:
            self.terms["dice"] = smp.losses.DiceLoss(mode="multilabel", from_logits=True)
        if bce_weight:
            self.terms["bce"] = torch.nn.BCEWithLogitsLoss()
        if tversky_weight:
            self.terms["tversky"] = smp.losses.TverskyLoss(
                mode="multilabel", from_logits=True, alpha=tversky_alpha, beta=tversky_beta)
        if lovasz_weight:
            self.terms["lovasz"] = smp.losses.LovaszLoss(mode="multilabel", from_logits=True)
        if focal_weight:
            self.terms["focal"] = smp.losses.FocalLoss(mode="multilabel")

    def forward(self, logits, target):
        return sum(self.weights[name] * term(logits, target) for name, term in self.terms.items())


def learning_rate_factor(epoch, warmup, max_epochs):
    """Linear warm-up, then cosine decay. Epochs count from 0."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(max_epochs - warmup, 1)))


def make_scheduler(optimizer, cfg):
    """Cosine with warm-up by default. "scheduler": "plateau" instead multiplies the learning rate
    by "plateau_factor" whenever validation mIoU has not improved for "plateau_patience" epochs."""
    if cfg.get("scheduler") == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=cfg.get("plateau_factor", 0.5),
            patience=cfg.get("plateau_patience", 3), min_lr=cfg.get("min_lr", 1e-6))
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: learning_rate_factor(e, cfg["warmup_epochs"], cfg["max_epochs"]))


def make_optimizer(model, cfg):
    """Adam with one learning rate by default (the baseline recipe). Optional keys:
    "optimizer": "adamw" with "weight_decay" (decoupled weight decay, the SegFormer paper's choice),
    and "decoder_lr_mult": the decoder and segmentation head learn this many times faster than the
    pretrained encoder (new layers start from random weights, the encoder does not)."""
    mult = cfg.get("decoder_lr_mult", 1.0)
    encoder = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder}
    rest = [p for p in model.parameters() if id(p) not in encoder_ids]
    groups = [{"params": encoder, "lr": cfg["lr"]}, {"params": rest, "lr": cfg["lr"] * mult}]
    if cfg.get("optimizer", "adam") == "adamw":
        return torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01))
    return torch.optim.Adam(groups, lr=cfg["lr"])


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None, class_names=None):
    """Returns (mean loss or None, SegmentationMetrics). Probability >= 0.5 decides every class."""
    model.eval()
    counter, total = None, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if loss_fn is not None:
            total += loss_fn(logits, y).item() * len(x)
        counter = counter or SegmentationMetrics(class_names or [str(i) for i in range(y.shape[1])])
        counter.update_probs(torch.sigmoid(logits), y >= 0.5)
    return (total / len(loader.dataset) if loss_fn else None), counter


def make_loaders(cfg):
    table, classes = load_table(), config_classes(cfg)
    train = SegDataset(subset_stems(table, "train"), cfg["image_size"], augment=cfg["augment"],
                       classes=classes)
    val = SegDataset(subset_stems(table, "val"), cfg["image_size"], classes=classes)
    options = {"num_workers": cfg["num_workers"], "persistent_workers": cfg["num_workers"] > 0}
    return (torch.utils.data.DataLoader(train, cfg["batch_size"], shuffle=True, drop_last=True,
                                        **options),
            torch.utils.data.DataLoader(val, cfg["batch_size"], **options))


def rng_states():
    states = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def set_rng_states(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


def run_experiment(cfg, resume=False):
    """resume=True continues from checkpoints/<name>_last.pt (written after every epoch), so a
    lost Colab session costs at most one epoch. Shuffling continues from the saved random state,
    so the result is close to, but not bit-identical with, an uninterrupted run."""
    name = cfg["name"]
    for d in ["checkpoints", "logs", "metrics"]:
        (RESULTS / d).mkdir(parents=True, exist_ok=True)
    last_path = RESULTS / "checkpoints" / f"{name}_last.pt"
    resume = resume and last_path.exists()
    log_file = open(RESULTS / "logs" / f"{name}.log", "a" if resume else "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    set_seed(cfg["seed"])
    device = get_device()
    train_loader, val_loader = make_loaders(cfg)
    model = build_model(cfg).to(device)
    loss_fn = SegLoss(
        cfg["dice_weight"], cfg["bce_weight"], cfg.get("tversky_weight", 0.0), cfg.get("tversky_alpha", 0.3),
        cfg.get("tversky_beta", 0.7), cfg.get("lovasz_weight", 0.0), cfg.get("focal_weight", 0.0)).to(device)
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    log(f"== {name} | {cfg['arch']} + {cfg['encoder']} | {len(config_classes(cfg))} classes | "
        f"device={device} | "
        f"params={count_parameters(model):,} | train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)}")

    history, best_miou, best_epoch, best_state = [], -1.0, 0, None
    first_epoch, earlier_seconds = 1, 0.0
    if resume:
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(last["state_dict"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        history, best_miou, best_epoch = last["history"], last["best_miou"], last["best_epoch"]
        first_epoch, earlier_seconds = last["epoch"] + 1, last["train_seconds"]
        set_rng_states(last["rng"])
        log(f"resumed after epoch {last['epoch']} (best so far: epoch {best_epoch}, "
            f"val mIoU {best_miou:.4f})")
    start = time.time() - earlier_seconds
    for epoch in range(first_epoch, cfg["max_epochs"] + 1):
        epoch_start = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        learning_rate = optimizer.param_groups[0]["lr"]
        val_loss, counter = evaluate(model, val_loader, device, loss_fn, config_classes(cfg))
        miou, seconds = counter.summary()["macro_miou"], time.time() - epoch_start
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(miou)
        else:
            scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_miou": miou, "seconds": seconds, "lr": learning_rate})
        log(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
            f"mIoU {miou:.4f} | lr {learning_rate:.1e} | {seconds:.0f}s")
        pd.DataFrame(history).to_csv(RESULTS / "logs" / f"{name}_history.csv", index=False)
        if miou > best_miou:
            best_miou, best_epoch = miou, epoch
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"state_dict": best_state, "config": cfg, "class_names": config_classes(cfg),
                        "best_epoch": best_epoch, "val_miou": best_miou},
                       RESULTS / "checkpoints" / f"{name}.pt")
        torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "history": history,
                    "best_miou": best_miou, "best_epoch": best_epoch,
                    "train_seconds": time.time() - start, "rng": rng_states()},
                   last_path.with_suffix(".tmp"))
        last_path.with_suffix(".tmp").replace(last_path)    # never leave a half-written file

    summary = {"name": name, "config": cfg, "device": str(device), "best_epoch": best_epoch,
               "best_val_miou": best_miou, "train_seconds": round(time.time() - start, 1),
               "parameters": count_parameters(model)}
    (RESULTS / "metrics" / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"done: best epoch {best_epoch}, val mIoU {best_miou:.4f}")
    log_file.close()
    del train_loader, val_loader               # stop loader workers now (see src/train.py)
    gc.collect()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs", nargs="+", help="one or more configs/seg_*.json files")
    parser.add_argument("--resume", action="store_true",
                        help="continue from checkpoints/<name>_last.pt if it exists")
    args = parser.parse_args()
    for path in args.configs:
        with open(path) as f:
            run_experiment(json.load(f), resume=args.resume)
