import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
import tensorflow as tf
from tensorflow import keras

# =========================
# CONFIG
# =========================
DATA_ROOT = "../data/mendeley_prepared"      # same as in training script
OUT_DIR   = "../artifacts_mnet_mendeley"     # same as in training script
MODEL_PATH = os.path.join(OUT_DIR, "ckpt_fine.keras")  # best fine-tuned model

IMG_SIZE   = 224
BATCH_SIZE = 32
AUTOTUNE   = tf.data.AUTOTUNE

os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# LOAD LABELS & DATA
# =========================
labels_path = os.path.join(OUT_DIR, "labels.txt")
with open(labels_path, "r") as f:
    class_names = [ln.strip() for ln in f if ln.strip()]
num_classes = len(class_names)
print("Classes:", class_names)
print("Num classes:", num_classes)

test_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_ROOT, "test"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,   # VERY IMPORTANT for matching preds to labels
)

test_ds = test_ds.prefetch(AUTOTUNE)

# =========================
# LOAD TRAINED MODEL
# =========================
print("Loading model from:", MODEL_PATH)
model = keras.models.load_model(MODEL_PATH, compile=False)

# =========================
# GET PREDICTIONS
# =========================
y_true = []
y_prob = []

for batch_images, batch_labels in test_ds:
    preds = model.predict(batch_images, verbose=0)
    y_prob.append(preds)
    y_true.append(batch_labels.numpy())

y_true = np.concatenate(y_true, axis=0)
y_prob = np.concatenate(y_prob, axis=0)   # shape: [N, num_classes]
y_pred = np.argmax(y_prob, axis=1)

print("y_true shape:", y_true.shape)
print("y_pred shape:", y_pred.shape)

# Save raw predictions if you ever want to re-use them
np.save(os.path.join(OUT_DIR, "y_true.npy"), y_true)
np.save(os.path.join(OUT_DIR, "y_prob.npy"), y_prob)
np.save(os.path.join(OUT_DIR, "y_pred.npy"), y_pred)

# =========================
# CONFUSION MATRIX (OPTIONAL – you already did this)
# =========================
cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
np.save(os.path.join(OUT_DIR, "confusion_matrix.npy"), cm)

# =========================
# PER-CLASS ACCURACY BAR CHART
# =========================
per_class_correct = np.zeros(num_classes, dtype=int)
per_class_total   = np.zeros(num_classes, dtype=int)

for t, p in zip(y_true, y_pred):
    per_class_total[t] += 1
    if t == p:
        per_class_correct[t] += 1

per_class_acc = per_class_correct / np.maximum(per_class_total, 1)

plt.figure(figsize=(12, 6))
indices = np.arange(num_classes)
plt.bar(indices, per_class_acc)
plt.xticks(indices, class_names, rotation=90)
plt.ylim(0.0, 1.05)
plt.ylabel("Accuracy")
plt.title("Per-class Accuracy (Test Set)")
plt.tight_layout()
acc_bar_path = os.path.join(OUT_DIR, "per_class_accuracy.png")
plt.savefig(acc_bar_path, dpi=300)
plt.close()
print("Saved per-class accuracy plot to:", acc_bar_path)

# =========================
# PRECISION / RECALL / F1 TABLE
# =========================
report_dict = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True,
    digits=4,
)

# Save as JSON
report_json_path = os.path.join(OUT_DIR, "classification_report.json")
with open(report_json_path, "w") as f:
    json.dump(report_dict, f, indent=2)
print("Saved classification report JSON to:", report_json_path)

# (Optional) also save as CSV if you have pandas
try:
    import pandas as pd

    df_report = pd.DataFrame(report_dict).T
    report_csv_path = os.path.join(OUT_DIR, "classification_report.csv")
    df_report.to_csv(report_csv_path)
    print("Saved classification report CSV to:", report_csv_path)
except ImportError:
    print("pandas not installed – skipping CSV export. "
          "Install with `pip install pandas` if needed.")

# =========================
# ROC CURVES (MICRO + MACRO)
# =========================
# For multi-class ROC, we do one-vs-rest.
y_true_onehot = keras.utils.to_categorical(y_true, num_classes=num_classes)

# Micro-average ROC
fpr_micro, tpr_micro, _ = roc_curve(y_true_onehot.ravel(), y_prob.ravel())
roc_auc_micro = auc(fpr_micro, tpr_micro)

# Macro-average ROC
fpr_dict = {}
tpr_dict = {}
roc_auc_dict = {}

for i in range(num_classes):
    fpr_dict[i], tpr_dict[i], _ = roc_curve(y_true_onehot[:, i], y_prob[:, i])
    roc_auc_dict[i] = auc(fpr_dict[i], tpr_dict[i])

# To get macro-average, interpolate all FPRs
all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(num_classes)]))
mean_tpr = np.zeros_like(all_fpr)

for i in range(num_classes):
    mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])

mean_tpr /= num_classes
roc_auc_macro = auc(all_fpr, mean_tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr_micro, tpr_micro,
         label=f"Micro-average ROC (AUC = {roc_auc_micro:.3f})")
plt.plot(all_fpr, mean_tpr,
         label=f"Macro-average ROC (AUC = {roc_auc_macro:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Chance")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Micro & Macro ROC Curves (Multi-class)")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()

roc_path = os.path.join(OUT_DIR, "roc_micro_macro.png")
plt.savefig(roc_path, dpi=300)
plt.close()
print("Saved ROC curves to:", roc_path)

print("All metrics & plots generated in:", OUT_DIR)