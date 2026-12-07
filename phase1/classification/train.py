"""Training: one reusable loop + a command-line entry point that runs experiment configs.

Usage (from the project folder):
    .venv/bin/python -m classification.train classification/configs/binary_finetune_lr1e-4.json [more configs ...]

Each run writes, inside results/:
    checkpoints/<name>.pt         best model (chosen by validation F1) + everything needed to reuse it
    logs/<name>.log               the printed training log
    logs/<name>_history.csv       loss / accuracy / F1 for every epoch
    metrics/<name>_summary.json   config, best epoch, timing, parameter counts
"""
import argparse
import copy
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # allow `python classification/train.py`
from src.data.dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD, RESULTS, load_table, make_loader
from classification.evaluate import best_f1_threshold, best_f1_thresholds, predict_loader
from classification.models import build_resnet18
from src.models.utils import count_parameters


def target_columns(task):
    return ["Crack"] if task == "binary" else CLASSES


def make_loss(train_targets, device):
    """BCEWithLogitsLoss with pos_weight = (#negatives / #positives) per output.

    Rare positives get a bigger weight, so the model cannot win by always answering "no".
    """
    positives = train_targets.sum(axis=0)
    negatives = len(train_targets) - positives
    pos_weight = torch.tensor(negatives / np.maximum(positives, 1), dtype=torch.float32)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))


def quick_scores(y_true, prob, task):
    """Accuracy and F1 at threshold 0.5 (multilabel: accuracy over all labels, macro F1)."""
    pred = prob >= 0.5
    accuracy = float((pred == (y_true >= 0.5)).mean())
    if task == "binary":
        return accuracy, f1_score(y_true.ravel(), pred.ravel(), zero_division=0)
    return accuracy, f1_score(y_true, pred, average="macro", zero_division=0)


# ------------------------------------------------------------------------- the training loop
def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """One pass over the training data. Returns (mean loss, accuracy)."""
    model.train()                              # train mode: BatchNorm uses batch statistics
    total_loss, correct, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)                      # 1. forward pass: images -> raw scores
        loss = loss_fn(logits, y)              # 2. how wrong are we?
        optimizer.zero_grad()                  # 3. forget last batch's gradients
        loss.backward()                        # 4. backpropagation: d(loss)/d(every weight)
        optimizer.step()                       # 5. Adam nudges every weight downhill
        total_loss += loss.item() * len(x)
        correct += ((logits > 0) == (y > 0.5)).sum().item()     # logit > 0  <=>  prob > 0.5
        count += y.numel()
    return total_loss / len(loader.dataset), correct / count


def fit(model, train_loader, val_loader, loss_fn, optimizer, device, task, max_epochs, patience,
        on_improve=None, log=print):
    """Train for up to max_epochs; keep the epoch with the best validation F1 (early stopping)."""
    history, best_f1, best_epoch, best_state, waited = [], -1.0, 0, None, 0
    for epoch in range(1, max_epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_prob, val_y = predict_loader(model, val_loader, device, loss_fn)
        val_acc, val_f1 = quick_scores(val_y, val_prob, task)
        seconds = time.time() - start
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1,
                        "seconds": seconds})
        log(f"epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f} F1 {val_f1:.3f} | {seconds:.0f}s")
        if val_f1 > best_f1:
            best_f1, best_epoch, waited = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            if on_improve:
                on_improve(epoch)
        else:
            waited += 1
            if waited >= patience:
                log(f"early stopping: no val-F1 improvement for {patience} epochs")
                break
    model.load_state_dict(best_state)          # go back to the best epoch's weights
    return pd.DataFrame(history), best_epoch, best_f1


# ------------------------------------------------------------- frozen backbone: cached features
@torch.no_grad()
def resnet18_embeddings(frame, device, image_size=224, num_workers=4):
    """512 ImageNet features per photo from the frozen ResNet-18 (computed once, then cached).

    A frozen backbone gives the same output every epoch, so running it once and training the head
    on the saved 512-number vectors is mathematically the same as training with the frozen network
    inside the loop (without augmentation) — just ~100x faster.
    """
    cache = RESULTS / "features" / f"resnet18_embeddings_{image_size}.npz"
    if not cache.exists():
        table = load_table()
        rows = table[table["subset"].isin(["train", "val", "test"])]
        backbone = build_resnet18()
        backbone.fc = nn.Identity()            # drop the head: output = the 512 pooled features
        backbone.to(device).eval()
        loader = make_loader(rows, ["Crack"], batch_size=64, num_workers=num_workers,
                             image_size=image_size)
        feats = [backbone(x.to(device)).cpu() for x, _ in loader]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, filename=rows["filename"].to_numpy(str), emb=torch.cat(feats).numpy())
    saved = np.load(cache)
    position = {f: i for i, f in enumerate(saved["filename"])}
    return saved["emb"][[position[f] for f in frame["filename"]]]


# ------------------------------------------------------------------------------- checkpoints
def save_checkpoint(path, model, cfg, columns, thresholds, extra=None):
    """Save weights + every piece of information predict.py needs to use them correctly."""
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "arch": "resnet18", "task": cfg["task"], "class_names": list(columns),
                "thresholds": [float(t) for t in thresholds], "image_size": cfg["image_size"],
                "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD),
                "preprocessing": "EXIF-rotate, RGB, bilinear resize to image_size x image_size "
                                 "(no crop), /255, ImageNet mean/std",
                "config": cfg, **(extra or {})}, path)


def run_experiment(cfg):
    name, task = cfg["name"], cfg["task"]
    for d in ["checkpoints", "logs", "metrics"]:
        (RESULTS / d).mkdir(parents=True, exist_ok=True)
    log_file = open(RESULTS / "logs" / f"{name}.log", "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    set_seed(cfg["seed"])
    device = get_device()
    table = load_table()
    train_df, val_df = table[table["subset"] == "train"], table[table["subset"] == "val"]
    columns = target_columns(task)
    loss_fn = make_loss(train_df[columns].to_numpy(dtype=float), device)
    frozen = cfg["strategy"] == "frozen"
    model = build_resnet18(len(columns), pretrained=True, freeze_backbone=frozen)
    checkpoint = RESULTS / "checkpoints" / f"{name}.pt"
    log(f"== {name} | task={task} strategy={cfg['strategy']} device={device} | "
        f"train={len(train_df)} val={len(val_df)} | trainable params="
        f"{count_parameters(model, trainable_only=True):,}")

    start = time.time()
    if frozen:
        # Train ONLY the head (a Linear layer) on the cached 512-d backbone features.
        emb_start = time.time()
        x_train = torch.tensor(resnet18_embeddings(train_df, device, cfg["image_size"]))
        x_val = torch.tensor(resnet18_embeddings(val_df, device, cfg["image_size"]))
        log(f"backbone features ready ({time.time() - emb_start:.0f}s; cached after first run)")
        y_train = torch.tensor(train_df[columns].to_numpy(dtype=np.float32))
        y_val = torch.tensor(val_df[columns].to_numpy(dtype=np.float32))
        shuffler = torch.Generator().manual_seed(cfg["seed"])
        train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=cfg["batch_size"],
                                  shuffle=True, generator=shuffler)
        val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=512)
        trained = model.fc.to(device)
        optimizer = torch.optim.AdamW(trained.parameters(), lr=cfg["lr"],
                                      weight_decay=cfg["weight_decay"])
        on_improve = None                      # the head is tiny; we save once at the end
    else:
        # Fine-tune EVERYTHING: backbone with a small learning rate, new head with a larger one.
        trained = model.to(device)
        train_loader = make_loader(train_df, columns, cfg["batch_size"], shuffle=True,
                                   augment=cfg.get("augment", True), image_size=cfg["image_size"],
                                   num_workers=cfg["num_workers"])
        val_loader = make_loader(val_df, columns, cfg["batch_size"] * 2,
                                 image_size=cfg["image_size"], num_workers=cfg["num_workers"])
        head = list(model.fc.parameters())
        backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
        optimizer = torch.optim.AdamW([{"params": backbone, "lr": cfg["lr"]},
                                       {"params": head, "lr": cfg["head_lr"]}],
                                      weight_decay=cfg["weight_decay"])

        def on_improve(epoch):                 # crash-safe: best weights so far go to disk now
            save_checkpoint(checkpoint, model, cfg, columns, [0.5] * len(columns),
                            {"best_epoch": epoch})

    history, best_epoch, best_f1 = fit(trained, train_loader, val_loader, loss_fn, optimizer,
                                       device, task, cfg["max_epochs"], cfg["patience"],
                                       on_improve, log)
    train_seconds = time.time() - start

    # Thresholds are chosen on VALIDATION predictions only (never on test).
    _, val_prob, val_y = predict_loader(trained, val_loader, device)
    if task == "binary":
        tuned = [best_f1_threshold(val_y, val_prob)]
        used = [0.5]                           # binary: report the plain 0.5 rule by default
    else:
        tuned = best_f1_thresholds(val_y, val_prob)
        used = tuned                           # multilabel: rare classes need their own threshold
    model.cpu()
    save_checkpoint(checkpoint, model, cfg, columns, used,
                    {"best_epoch": best_epoch, "val_tuned_thresholds": [float(t) for t in tuned]})

    history.to_csv(RESULTS / "logs" / f"{name}_history.csv", index=False)
    summary = {"name": name, "config": cfg, "device": str(device), "best_epoch": best_epoch,
               "epochs_run": len(history), "best_val_f1": best_f1,
               "train_seconds": round(train_seconds, 1),
               "parameters_total": count_parameters(model),
               "parameters_trained": count_parameters(model.fc) if frozen
               else count_parameters(model),
               "val_tuned_thresholds": [float(t) for t in tuned], "checkpoint": checkpoint.name}
    (RESULTS / "metrics" / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"done: best epoch {best_epoch}, val F1 {best_f1:.3f}, {train_seconds:.0f}s")
    log_file.close()
    del train_loader, val_loader               # stop the loader worker processes now: on macOS,
    gc.collect()                               # leftover workers can stall interpreter exit
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs", nargs="+", help="one or more classification/configs/*.json files")
    for path in parser.parse_args().configs:
        with open(path) as f:
            run_experiment(json.load(f))
