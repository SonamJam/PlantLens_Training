import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

import tensorflow as tf
from tensorflow import keras

# --- CONFIG: must match train script ---
DATA_ROOT = "../data/plantlens_dataset_prepared"
OUT_DIR   = "../artifacts_mnet_plantlens"
IMG_SIZE  = 224
BATCH_SIZE = 32

# ---------- Load test dataset ----------
test_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_ROOT, "test"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)

class_names = test_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

# ---------- Load best model checkpoint ----------
ckpt_path = os.path.join(OUT_DIR, "ckpt_fine.keras")
print("Loading model from:", ckpt_path)
model = keras.models.load_model(ckpt_path)

# ---------- Collect predictions ----------
y_true = []
y_pred = []

for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    preds_idx = np.argmax(preds, axis=1)

    y_true.extend(labels.numpy().tolist())
    y_pred.extend(preds_idx.tolist())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# ---------- Confusion matrix ----------
cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))

fig, ax = plt.subplots(figsize=(10, 10))
im = ax.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix (Test Set)")
plt.colorbar(im, ax=ax)

tick_marks = np.arange(num_classes)
ax.set_xticks(tick_marks)
ax.set_yticks(tick_marks)
ax.set_xticklabels(class_names, rotation=90)
ax.set_yticklabels(class_names)

ax.set_ylabel("True label")
ax.set_xlabel("Predicted label")

plt.tight_layout()
cm_path = os.path.join(OUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=200)
print("Saved confusion matrix to:", cm_path)

# ---------- Per-class accuracy ----------
class_acc = []
for i in range(num_classes):
    mask = (y_true == i)
    if mask.sum() == 0:
        acc_i = 0.0
    else:
        acc_i = (y_pred[mask] == y_true[mask]).mean()
    class_acc.append(acc_i)

# Sort by accuracy (optional)
sorted_idx = np.argsort(class_acc)
sorted_names = [class_names[i] for i in sorted_idx]
sorted_acc   = [class_acc[i] for i in sorted_idx]

plt.figure(figsize=(10, 8))
plt.barh(sorted_names, sorted_acc)
plt.xlabel("Accuracy")
plt.title("Per-Class Accuracy (Test Set)")
plt.xlim(0, 1.0)
plt.tight_layout()
per_class_path = os.path.join(OUT_DIR, "per_class_accuracy.png")
plt.savefig(per_class_path, dpi=200)
print("Saved per-class accuracy plot to:", per_class_path)