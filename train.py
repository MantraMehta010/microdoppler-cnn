"""
train.py
========
Training script for the Micro-Doppler CNN.

Usage:
    python train.py \
        --data_dir data/spectrograms \
        --epochs 50 \
        --batch_size 32 \
        --lr 1e-3 \
        --img_size 128 \
        --save_dir models/checkpoints
"""

import os
import sys
import time
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

# Local imports
sys.path.insert(0, os.path.dirname(__file__))
from models.cnn_model import MicroDopplerCNN
from utils.dataset import build_dataloaders
from utils.metrics import plot_training_curves, print_report, plot_confusion_matrix



def parse_args():
    p = argparse.ArgumentParser(description="Train MicroDoppler CNN")
    p.add_argument("--data_dir",   type=str,   default="data/spectrograms")
    p.add_argument("--save_dir",   type=str,   default="models/checkpoints")
    p.add_argument("--results_dir",type=str,   default="results/plots")
    p.add_argument("--epochs",     type=int,   default=50)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--weight_decay",type=float,default=1e-4)
    p.add_argument("--img_size",   type=int,   default=128)
    p.add_argument("--dropout",    type=float, default=0.25)
    p.add_argument("--num_workers",type=int,   default=4)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--no_augment", action="store_true", help="Disable data augmentation")
    return p.parse_args()


# ── One epoch helpers ─────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct      = 0
    total        = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct      = 0
    total        = 0
    all_preds    = []
    all_labels   = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return running_loss / total, correct / total, all_preds, all_labels


# ── Main training loop ────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    print(f"\n{'='*55}")
    print(f"  Micro-Doppler CNN Training  |  ASTRODRONES_BITS")
    print(f"  Device: {device}")
    print(f"{'='*55}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("Loading datasets …")
    loaders = build_dataloaders(
        args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    if "train" not in loaders:
        print("ERROR: No training data found. Run utils/spectrogram.py first.")
        sys.exit(1)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = MicroDopplerCNN(num_classes=2, dropout_conv=args.dropout).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    os.makedirs(args.save_dir,   exist_ok=True)
    os.makedirs(args.results_dir,exist_ok=True)

    best_val_acc  = 0.0
    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []

    # ── Epoch loop ─────────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device)

        if "val" in loaders:
            va_loss, va_acc, _, _ = evaluate(model, loaders["val"], criterion, device)
        else:
            va_loss, va_acc = tr_loss, tr_acc   # fallback if no val split

        scheduler.step()
        elapsed = time.time() - t0

        train_losses.append(tr_loss);  val_losses.append(va_loss)
        train_accs.append(tr_acc);     val_accs.append(va_acc)

        print(
            f"  Epoch {epoch:3d}/{args.epochs} | "
            f"Train  loss={tr_loss:.4f}  acc={tr_acc:.4f} | "
            f"Val  loss={va_loss:.4f}  acc={va_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        # Save best checkpoint
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            ckpt_path = os.path.join(args.save_dir, "best_model.pth")
            torch.save(
                {
                    "epoch":      epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc":    va_acc,
                    "args":       vars(args),
                },
                ckpt_path,
            )
            print(f"  ★  New best model saved  (val_acc={va_acc:.4f})  → {ckpt_path}")

    print(f"\n✓  Training complete.  Best val accuracy: {best_val_acc:.4f}")

    # ── Final test evaluation ──────────────────────────────────────────────────
    if "test" in loaders:
        print("\nRunning test-set evaluation …")
        # Load best weights
        ckpt = torch.load(os.path.join(args.save_dir, "best_model.pth"), map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

        _, _, preds, labels = evaluate(model, loaders["test"], criterion, device)
        print_report(labels, preds)
        plot_confusion_matrix(labels, preds, os.path.join(args.results_dir, "confusion_matrix.png"))

    # ── Plots ──────────────────────────────────────────────────────────────────
    plot_training_curves(
        train_losses, val_losses, train_accs, val_accs,
        os.path.join(args.results_dir, "training_curves.png"),
    )

    print("\n✓  All done.  Results saved to:", args.results_dir)


if __name__ == "__main__":
    main()
