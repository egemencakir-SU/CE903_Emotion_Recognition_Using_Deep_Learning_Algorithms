import os
import sys
import json
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# allow imports from project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dataset_vit import JsonImageDataset
from models.vit_baseline import build_vit


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=str, default="data/test.json", help="Path to eval json")
    parser.add_argument("--ckpt", type=str, default="outputs/vit_best.pth", help="Path to checkpoint")
    args = parser.parse_args()

    device = get_device()
    print("Device:", device)

    test_json = args.json
    ckpt_path = Path(args.ckpt)

    if not Path(test_json).exists():
        raise FileNotFoundError(f"JSON not found: {test_json}")

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = ckpt["idx_to_class"]
    epoch = ckpt.get("epoch", "unknown")

    print("Loaded checkpoint:", str(ckpt_path))
    print("Checkpoint epoch:", epoch)
    print("Classes:", class_to_idx)

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    ds = JsonImageDataset(test_json, transform=tf, class_to_idx=class_to_idx)

    batch_size = 64 if device.type == "cuda" else 32
    num_workers = 4 if device.type == "cuda" else 0

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    model = build_vit(
        num_classes=len(class_to_idx),
        pretrained=False,
        model_name="vit_base_patch16_224",
        drop_rate=0.0,
        drop_path_rate=0.0,
        freeze_backbone=False
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    amp_enabled = (device.type == "cuda")

    y_true, y_pred = [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, dtype=torch.long, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(x)

        preds = logits.argmax(dim=1)
        y_true.extend(y.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    labels_sorted = list(range(len(class_to_idx)))
    target_names = [idx_to_class[i] for i in labels_sorted]

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)

    print(f"\nEval JSON: {test_json}")
    print("Accuracy:", f"{acc:.4f}")
    print("\nConfusion Matrix (rows=true, cols=pred):\n", cm)
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    # output name
    out_name = "manual_test_report.json" if "manual_test" in test_json.replace("\\", "/") else "test_report.json"

    report = {
        "eval_json": test_json,
        "checkpoint": str(ckpt_path),
        "epoch": epoch,
        "accuracy": acc,
        "classes": class_to_idx,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=target_names, digits=4, output_dict=True
        ),
    }

    with open(out_dir / out_name, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ Saved: outputs/{out_name}")


if __name__ == "__main__":
    main()
