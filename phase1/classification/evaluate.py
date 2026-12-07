"""Metrics and plots shared by every script."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)


@torch.no_grad()
def predict_loader(model, loader, device, loss_fn=None):
    """Run a model over a DataLoader. Returns (mean loss or None, probabilities, targets)."""
    model.eval()                                   # eval mode: BatchNorm uses stored statistics
    probs, targets, total_loss = [], [], 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if loss_fn is not None:
            total_loss += loss_fn(logits, y).item() * len(x)
        probs.append(torch.sigmoid(logits).cpu())   # logit -> probability in (0, 1)
        targets.append(y.cpu())
    probs, targets = torch.cat(probs).numpy(), torch.cat(targets).numpy()
    return (total_loss / len(probs) if loss_fn else None), probs, targets


# ---------------------------------------------------------------------------------- binary
def binary_metrics(y_true, prob, threshold=0.5):
    """All binary scores. `prob` = predicted probability of class 1 (Crack)."""
    y_true = np.asarray(y_true).astype(int).ravel()
    prob = np.asarray(prob, dtype=float).ravel()
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    # ROC-AUC / PR-AUC need a real score that varies; a constant predictor has no ranking.
    has_ranking = both_classes and np.unique(prob).size > 1
    return {"accuracy": accuracy_score(y_true, pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, prob) if has_ranking else np.nan,
            "pr_auc": average_precision_score(y_true, prob) if has_ranking else np.nan,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": threshold}


def best_f1_threshold(y_true, prob, grid=np.linspace(0.05, 0.95, 91)):
    """Threshold that gives the highest F1 on THESE labels (only ever call it on validation data)."""
    y_true = np.asarray(y_true).astype(int).ravel()
    scores = [f1_score(y_true, np.asarray(prob).ravel() >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


# ------------------------------------------------------------------------------ multilabel
def multilabel_report(Y_true, P, class_names, thresholds=0.5):
    """Per-class table + summary scores. Y_true, P have shape (n_images, n_classes)."""
    Y_true = np.asarray(Y_true).astype(int)
    thresholds = np.broadcast_to(np.asarray(thresholds, dtype=float), (Y_true.shape[1],))
    Y_pred = (P >= thresholds).astype(int)
    rows = []
    for k, name in enumerate(class_names):
        y, p, s = Y_true[:, k], Y_pred[:, k], P[:, k]
        rows.append({"class": name, "positives": int(y.sum()), "threshold": thresholds[k],
                     "precision": precision_score(y, p, zero_division=0),
                     "recall": recall_score(y, p, zero_division=0),
                     "f1": f1_score(y, p, zero_division=0),
                     "ap": average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan})
    table = pd.DataFrame(rows)
    summary = {"micro_f1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
               "macro_f1": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
               "samples_f1": f1_score(Y_true, Y_pred, average="samples", zero_division=0),
               "mean_ap": table["ap"].mean(),
               "exact_match_ratio": float((Y_pred == Y_true).all(axis=1).mean()),
               "hamming_loss": float((Y_pred != Y_true).mean())}
    return table, summary


def best_f1_thresholds(Y_true, P):
    """One F1-maximising threshold per class (chosen on validation data only)."""
    return np.array([best_f1_threshold(Y_true[:, k], P[:, k]) for k in range(Y_true.shape[1])])


# ----------------------------------------------------------------------------------- plots
def plot_confusion(ax, metrics, title):
    """Draw a 2x2 confusion matrix from a binary_metrics() dict."""
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["no crack", "crack"])
    ax.set_yticks([0, 1], ["no crack", "crack"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)


def plot_history(axes, history, label):
    """Loss and accuracy curves (train dashed, val solid) from a training-history DataFrame."""
    line, = axes[0].plot(history["epoch"], history["val_loss"], "-o", ms=3, label=f"{label} val")
    axes[0].plot(history["epoch"], history["train_loss"], "--", color=line.get_color(),
                 label=f"{label} train")
    axes[1].plot(history["epoch"], history["val_acc"], "-o", ms=3, color=line.get_color())
    axes[1].plot(history["epoch"], history["train_acc"], "--", color=line.get_color())
    axes[2].plot(history["epoch"], history["val_f1"], "-o", ms=3, color=line.get_color())
    for ax, name in zip(axes, ["loss", "accuracy", "val F1"]):
        ax.set_xlabel("epoch")
        ax.set_ylabel(name)
