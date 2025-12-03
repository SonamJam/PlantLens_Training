import os
import json
import matplotlib.pyplot as plt

OUT_DIR = "../artifacts_mnet_plantlens" 
history_path = os.path.join(OUT_DIR, "history.json")

with open(history_path, "r") as f:
    history = json.load(f)

# Helper to safely get a metric (may not exist)
def get_list(name):
    return history.get(name, [])

epochs = range(1, len(get_list("acc")) + 1)

# ---------- 1) Accuracy ----------
plt.figure()
plt.plot(epochs, get_list("acc"), label="Train acc")
plt.plot(epochs, get_list("val_acc"), label="Val acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "acc_curve.png"), dpi=200)

# ---------- 2) Top-3 Accuracy ----------
if "top3" in history and "val_top3" in history:
    plt.figure()
    plt.plot(epochs, get_list("top3"), label="Train top-3")
    plt.plot(epochs, get_list("val_top3"), label="Val top-3")
    plt.xlabel("Epoch")
    plt.ylabel("Top-3 Accuracy")
    plt.title("Training vs Validation Top-3 Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "top3_curve.png"), dpi=200)

# ---------- 3) Loss ----------
plt.figure()
plt.plot(epochs, get_list("loss"), label="Train loss")
plt.plot(epochs, get_list("val_loss"), label="Val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss_curve.png"), dpi=200)

print("Saved plots to:")
print(os.path.join(OUT_DIR, "acc_curve.png"))
print(os.path.join(OUT_DIR, "loss_curve.png"))
if "top3" in history:
    print(os.path.join(OUT_DIR, "top3_curve.png"))