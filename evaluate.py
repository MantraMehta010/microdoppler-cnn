"""
evaluate.py
===========
Evaluate a trained checkpoint on the test split.

Usage:
    python evaluate.py \
        --data_dir data/spectrograms/test \
        --checkpoint models/checkpoints/best_model.pth
"""

import os
import sys
import argparse

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from models.cnn_model import MicroDopplerCNN
from utils.dataset import SpectrogramDataset, get_eval_transform, IDX_TO_CLASS
from utils.metrics import print_report, plot_confusion_matrix, compute_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    type=str, required=True, help="Path to test folder")
    p.add_argument("--checkpoint",  type=str, required=True, help="Path to .pth checkpoint")
    p.add_argument("--img_size",    type=int, default=128)
    p.add_argument("--batch_size",  type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--results_dir", type=str, default="results/plots")
    return p.parse_args()


@torch.no_grad()
def run_evaluation(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        preds  = model(images).argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())
    return all_labels, all_preds


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load model ─────────────────────────────────────────────────────────────
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model = MicroDopplerCNN(num_classes=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    print(f"  Loaded checkpoint from epoch {ckpt.get('epoch', '?')} "
          f"(val_acc={ckpt.get('val_acc', 0):.4f})")

    # ── Build test loader ──────────────────────────────────────────────────────
    dataset = SpectrogramDataset(args.data_dir, transform=get_eval_transform(args.img_size))
    loader  = DataLoader(dataset, batch_size=args.batch_size,
                         shuffle=False, num_workers=args.num_workers)
    print(f"  Test samples: {len(dataset)}  ({dataset.class_counts()})\n")

    # ── Evaluate ───────────────────────────────────────────────────────────────
    labels, preds = run_evaluation(model, loader, device)
    print_report(labels, preds)
    plot_confusion_matrix(
        labels, preds,
        os.path.join(args.results_dir, "test_confusion_matrix.png"),
    )


if __name__ == "__main__":
    main()
