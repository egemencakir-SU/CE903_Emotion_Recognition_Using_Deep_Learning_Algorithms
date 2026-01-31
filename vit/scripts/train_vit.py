import json
import os
import sys
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

# Allow imports from project root (models/)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dataset_vit import JsonImageDataset
from models.vit_baseline import build_vit


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # GPU speed settings
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


def compute_class_weights(samples, class_to_idx):
    counts = {k: 0 for k in class_to_idx.keys()}
    for s in samples:
        counts[s["label"]] += 1

    total = sum(counts.values())
    weights = []
    for lab in sorted(class_to_idx.keys(), key=lambda x: class_to_idx[x]):
        c = counts[lab]
        weights.append(total / max(1, c))

    w = torch.tensor(weights, dtype=torch.float32)
    w = w / w.mean()  # normalize
    return w, counts


def load_logs(path: Path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_logs(path: Path, logs):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)


def train_one_epoch(model, loader, criterion, optimizer, device, amp_enabled: bool):
    model.train()
    running_loss = 0.0
    running_acc = 0.0

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, dtype=torch.long, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        running_acc += accuracy_from_logits(logits, y)

    n = max(1, len(loader))
    return running_loss / n, running_acc / n


@torch.no_grad()
def validate(model, loader, criterion, device, amp_enabled: bool):
    model.eval()
    running_loss = 0.0
    running_acc = 0.0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, dtype=torch.long, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(x)
            loss = criterion(logits, y)

        running_loss += loss.item()
        running_acc += accuracy_from_logits(logits, y)

    n = max(1, len(loader))
    return running_loss / n, running_acc / n


def main():
    set_seed(42)
    device = get_device()
    print("Device:", device)

    train_json = "data/train.json"
    val_json = "data/val.json"

    # Face-safe + GPU-friendly transforms
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.ColorJitter(0.15, 0.15, 0.08, 0.02)], p=0.6),
        transforms.RandomGrayscale(p=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    train_ds = JsonImageDataset(train_json, transform=train_tf, class_to_idx=None)
    class_to_idx = train_ds.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    val_ds = JsonImageDataset(val_json, transform=val_tf, class_to_idx=class_to_idx)

    print("Classes:", class_to_idx)
    print("Train samples:", len(train_ds), "Val samples:", len(val_ds))

    # RTX 5080 defaults (adjust if needed)
    batch_size = 64
    num_workers = 4
    pin_memory = (device.type == "cuda")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2
    )

    # Build model (keep model_name consistent with eval_vit.py)
    model = build_vit(
        num_classes=len(class_to_idx),
        pretrained=True,
        model_name="vit_base_patch16_224",
        drop_rate=0.1,
        drop_path_rate=0.1,
        freeze_backbone=False
    ).to(device)

    # Optional class weights (helps neutral class usually)
    use_class_weights = True
    class_weights = None
    if use_class_weights:
        w, counts = compute_class_weights(train_ds.samples, class_to_idx)
        class_weights = w.to(device)
        print("Train label counts:", counts)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)

    epochs = 10
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    amp_enabled = (device.type == "cuda")

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    # Save label mapping
    with open(out_dir / "class_to_idx.json", "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2)

    # Training log (for curves)
    log_path = out_dir / "training_log.json"
    logs = []  # start fresh each run (you can load_logs(log_path) if you want to append)

    best_val_acc = 0.0
    best_epoch = 0
    patience = 3
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, amp_enabled
        )

        val_loss, val_acc = validate(
            model, val_loader, criterion, device, amp_enabled
        )

        scheduler.step()

        dt = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
            f"time {dt:.1f}s"
        )

        # Save logs each epoch
        logs.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })
        save_logs(log_path, logs)

        # Save latest each epoch
        latest_path = out_dir / "vit_last.pth"
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "class_to_idx": class_to_idx,
            "idx_to_class": idx_to_class,
        }, latest_path)

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve = 0

            best_path = out_dir / "vit_best.pth"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class,
            }, best_path)

            print("  ✅ Saved best:", str(best_path))
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  ⏹️ Early stopping (no improvement for {patience} epochs).")
                break

    print(f"Best val acc: {best_val_acc:.4f} (epoch {best_epoch})")
    print(f"✅ Saved training log: {log_path}")


if __name__ == "__main__":
    main()
