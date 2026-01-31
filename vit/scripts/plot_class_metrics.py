import json
import matplotlib.pyplot as plt
import numpy as np

with open("outputs/test_report.json", "r", encoding="utf-8") as f:
    report = json.load(f)

metrics = report["classification_report"]

classes = [c for c in metrics.keys() if c not in ("accuracy", "macro avg", "weighted avg")]

precision = [metrics[c]["precision"] for c in classes]
recall = [metrics[c]["recall"] for c in classes]
f1 = [metrics[c]["f1-score"] for c in classes]

x = np.arange(len(classes))
width = 0.25

plt.figure(figsize=(8, 5))
plt.bar(x - width, precision, width, label="Precision")
plt.bar(x, recall, width, label="Recall")
plt.bar(x + width, f1, width, label="F1-score")

plt.xticks(x, classes)
plt.ylim(0, 1.0)
plt.ylabel("Score")
plt.title("Class-wise Performance (ViT on RAVDESS)")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/class_metrics.png", dpi=300)
plt.show()
