import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load test report
with open("outputs/test_report.json", "r", encoding="utf-8") as f:
    report = json.load(f)

cm = np.array(report["confusion_matrix"])
classes = list(report["classes"].keys())

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("ViT Confusion Matrix (RAVDESS)")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=300)
plt.show()
