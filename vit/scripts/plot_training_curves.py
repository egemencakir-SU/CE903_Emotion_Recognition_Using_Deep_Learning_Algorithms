import json
import matplotlib.pyplot as plt

with open("outputs/training_log.json", "r") as f:
    logs = json.load(f)

epochs = [l["epoch"] for l in logs]
train_acc = [l["train_acc"] for l in logs]
val_acc = [l["val_acc"] for l in logs]
train_loss = [l["train_loss"] for l in logs]
val_loss = [l["val_loss"] for l in logs]

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, label="Train")
plt.plot(epochs, val_acc, label="Validation")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, label="Train")
plt.plot(epochs, val_loss, label="Validation")
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/training_curves.png", dpi=300)
plt.show()
