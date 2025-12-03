# plot_training_curves.py
import json, os, sys
import matplotlib.pyplot as plt

def load_histories(out_dir):
    head = os.path.join(out_dir, "history_head.json")
    fine = os.path.join(out_dir, "history_fine.json")
    if not os.path.exists(head) or not os.path.exists(fine):
        raise FileNotFoundError(f"Missing history JSON in {out_dir}. Expected history_head.json & history_fine.json")

    with open(head, "r") as f:
        h_head = json.load(f)
    with open(fine, "r") as f:
        h_fine = json.load(f)
    return h_head, h_fine

def concat_histories(h_head, h_fine):
    # Concatenate lists, keeping order: head epochs then fine-tuning epochs
    def cat(key):
        return (h_head.get(key, []) or []) + (h_fine.get(key, []) or [])
    return {
        "accuracy": cat("accuracy") or cat("acc"),  # support either key
        "val_accuracy": cat("val_accuracy") or cat("val_acc"),
        "loss": cat("loss"),
        "val_loss": cat("val_loss"),
    }

def plot_series(train, val, title, ylabel, out_png):
    plt.figure()
    plt.plot(train, label="train")
    plt.plot(val, label="val")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print(f"Saved {out_png}")

if __name__ == "__main__":
    # Usage: python plot_training_curves.py ../artifacts_mnet_mendeley
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "../artifacts_mnet_mendeley"
    h_head, h_fine = load_histories(out_dir)
    H = concat_histories(h_head, h_fine)

    plot_series(H["accuracy"], H["val_accuracy"], "Accuracy per Epoch", "Accuracy", os.path.join(out_dir, "accuracy_curve.png"))
    plot_series(H["loss"], H["val_loss"], "Loss per Epoch", "Loss", os.path.join(out_dir, "loss_curve.png"))