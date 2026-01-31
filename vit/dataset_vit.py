import json
import os
from typing import Dict, Optional, List, Any

from PIL import Image
from torch.utils.data import Dataset


class JsonImageDataset(Dataset):
    """
    Expects JSON list entries like:
      {"path": "...", "label": "happy", "video": "..."}
    """

    def __init__(self, json_path: str, transform=None, class_to_idx: Optional[Dict[str, int]] = None):
        self.json_path = json_path
        self.transform = transform

        with open(json_path, "r", encoding="utf-8") as f:
            self.samples: List[Dict[str, Any]] = json.load(f)

        if not self.samples:
            raise RuntimeError(f"Empty dataset json: {json_path}")

        # Build mapping if not provided
        if class_to_idx is None:
            labels = sorted({s["label"] for s in self.samples})
            self.class_to_idx = {lab: i for i, lab in enumerate(labels)}
        else:
            self.class_to_idx = dict(class_to_idx)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        path = s["path"]
        label = s["label"]

        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing file: {path}")

        img = Image.open(path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        y = self.class_to_idx[label]
        return img, y
