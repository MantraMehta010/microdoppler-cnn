"""
utils/metrics.py
================
Evaluation metrics and visualisation helpers.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

CLASSES = ["Bird", "Drone"]


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    """Return a dict of key classification metrics."""
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="binary", pos_label=1),
        "recall":    recall_score(y_true, y_pred, average="binary", pos_label=1),
        "f1":        f1_score(y_true, y_pred, average="binary", pos_label=1),
    }


def print_report(y_true: list[int], y_pred: list[int]) -> None:
    print("\n" + "=" * 55)
    print("  Classification Report")
    print("=" * 55)
    print(classification_report(y_true, y_pred, target_names=CLASSES))

    m = compute_metrics(y_true, y_pred)
    print(f"  Accuracy  : {m['accuracy']:.4f}")
    print(f"  Precision : {m['precision']:.4f}")
    print(f"  Recall    : {m['recall']:.4f}")
    print(f"  F1-Score  : {m['f1']:.4f}")
    print("=" * 55 + "\n")


def plot_confusion_matrix(y_true: list[int], y_pred: list[int], save_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASSES, yticklabels=CLASSES, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Drone vs Bird")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  ✓  Confusion matrix saved → {save_path}")


def plot_training_curves(
    train_losses: list[float],
    val_losses: list[float],
    train_accs: list[float],
    val_accs: list[float],
    save_path: str,
) -> None:
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_losses, label="Train Loss", color="#2563EB")
    ax1.plot(epochs, val_losses,   label="Val Loss",   color="#DC2626", linestyle="--")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, train_accs, label="Train Acc", color="#16A34A")
    ax2.plot(epochs, val_accs,   label="Val Acc",   color="#D97706", linestyle="--")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle("MicroDoppler CNN — Training Curves", fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  ✓  Training curves saved → {save_path}")
