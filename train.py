"""
train.py — DeepShield AI Training Script (upgraded)
=====================================================
Supports multiple dataset sources merged into a unified pipeline.

Dataset structure expected (after prepare_dataset.py):
    data/
    ├── train/
    │   ├── fake/
    │   └── real/
    ├── val/
    │   ├── fake/
    │   └── real/
    └── test/
        ├── fake/
        └── real/

OR legacy flat structure (auto-detected):
    data/
    ├── fake/
    └── real/

Usage:
    python train.py
    python train.py --epochs 20 --lr 0.0001 --batch-size 32
    python train.py --data-dir ./data --output model.pth --freeze-backbone
    python train.py --data-dir ./data --early-stop 5
"""

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils import build_resnet18, get_device

# ──────────────────────────────────────────────
# Transforms  (more aggressive augmentation)
# ──────────────────────────────────────────────

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.ColorJitter(brightness=0.3, contrast=0.3,
                           saturation=0.2, hue=0.05),
    transforms.RandomGrayscale(p=0.05),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05),
                            scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.1),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ──────────────────────────────────────────────
# Dataset helpers
# ──────────────────────────────────────────────

def detect_dataset_structure(data_dir: str) -> str:
    """
    Returns 'split' if data_dir/train/ exists, else 'flat'.
    """
    if (Path(data_dir) / "train").is_dir():
        return "split"
    return "flat"


def make_weighted_sampler(dataset) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler to handle class imbalance.
    Balances fake / real so each epoch sees equal representation.
    """
    targets = [s[1] for s in dataset.samples]
    class_counts = [0] * len(dataset.classes)
    for t in targets:
        class_counts[t] += 1

    weights_per_class = [1.0 / c if c > 0 else 0.0 for c in class_counts]
    sample_weights = [weights_per_class[t] for t in targets]

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

# ──────────────────────────────────────────────
# Training / validation loops
# ──────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

    return running_loss / total, 100.0 * correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += images.size(0)

    return running_loss / total, 100.0 * correct / total

# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train DeepShield ResNet18 classifier"
    )
    parser.add_argument("--data-dir",        default="data",      help="Path to data/ folder")
    parser.add_argument("--output",          default="model.pth", help="Output checkpoint path")
    parser.add_argument("--epochs",    type=int,   default=15)
    parser.add_argument("--batch-size", type=int,  default=32)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--val-split",  type=float, default=0.2,
                        help="Validation fraction (flat structure only)")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Freeze ResNet feature layers, train fc only")
    parser.add_argument("--no-balance",      action="store_true",
                        help="Disable weighted sampler (class balancing)")
    parser.add_argument("--early-stop", type=int, default=0,
                        help="Stop after N epochs with no val improvement (0=off)")
    args = parser.parse_args()

    device = get_device()
    print(f"[Train] Device: {device}")

    structure = detect_dataset_structure(args.data_dir)
    print(f"[Train] Dataset structure detected: {structure!r}")

    # ── Build datasets ──
    if structure == "split":
        train_ds = datasets.ImageFolder(
            os.path.join(args.data_dir, "train"),
            transform=TRAIN_TRANSFORM,
        )
        val_ds = datasets.ImageFolder(
            os.path.join(args.data_dir, "val"),
            transform=VAL_TRANSFORM,
        )
        class_to_idx = train_ds.class_to_idx
    else:
        # Legacy flat: data/fake/ + data/real/
        full_ds = datasets.ImageFolder(args.data_dir, transform=TRAIN_TRANSFORM)
        val_size = int(len(full_ds) * args.val_split)
        train_size = len(full_ds) - val_size
        train_ds, val_ds = random_split(full_ds, [train_size, val_size])
        # Give val subset correct transform
        val_ds.dataset = datasets.ImageFolder(
            args.data_dir, transform=VAL_TRANSFORM
        )
        class_to_idx = full_ds.class_to_idx

    print(f"[Train] Classes     : {class_to_idx}")
    print(f"[Train] Train size  : {len(train_ds)}")
    print(f"[Train] Val size    : {len(val_ds)}")

    # ── Sampler (class balance) ──
    sampler = None
    shuffle = True
    if not args.no_balance and structure == "split":
        sampler = make_weighted_sampler(train_ds)
        shuffle = False   # sampler is exclusive with shuffle
        print("[Train] Class-balanced WeightedRandomSampler enabled")

    num_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=shuffle, sampler=sampler,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    # ── Model ──
    model = build_resnet18(num_classes=2, pretrained=True)

    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if "fc" not in name:
                param.requires_grad = False
        print("[Train] Backbone frozen — only fc layer will train")

    model.to(device)

    # ── Optimiser + Scheduler ──
    params = filter(lambda p: p.requires_grad, model.parameters())
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    patience_counter = 0

    # ── Training loop ──
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch:02d}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.1f}%  |  "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.1f}%  |  "
            f"LR: {scheduler.get_last_lr()[0]:.2e}  |  {elapsed:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": class_to_idx,
                    "epoch": epoch,
                    "val_acc": val_acc,
                },
                args.output,
            )
            print(f"  ✓ Saved best model → {args.output}  (val_acc={val_acc:.1f}%)")
        else:
            patience_counter += 1
            if args.early_stop > 0 and patience_counter >= args.early_stop:
                print(
                    f"\n[Train] Early stopping triggered — "
                    f"no improvement for {args.early_stop} epochs."
                )
                break

    print(f"\n[Train] Done. Best val accuracy: {best_val_acc:.1f}%")
    print(f"[Train] Checkpoint saved to: {args.output}")


if __name__ == "__main__":
    main()
