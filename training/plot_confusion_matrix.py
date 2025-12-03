# training/plot_confusion_matrix.py
import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# =============================
# Load artifacts
# =============================
ARTIFACT_DIR = sys.argv[1] if len(sys.argv) > 1 else "../artifacts_mnet_mendeley"
LABELS_FILE = os.path.join(ARTIFACT_DIR, "labels.txt")

DATA_ROOT = "../data/mendeley_prepared"
IMG_SIZE = 224
BATCH_SIZE = 32

# Load labels
with open(LABELS_FILE, "r") as f:
    class_names = [line.strip() for line in f.readlines()]

num_classes = len(class_names)

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_ROOT, "test"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_ds = test_ds.map(lambda x, y: (x / 255.0, y))

# Load best fine-tuned model checkpoint
model_path = os.path.join(ARTIFACT_DIR, "ckpt_fine.keras")
model = tf.keras.models.load_model(model_path)

# Predict
y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
y_pred_probs = model.predict(test_ds)
y_pred = np.argmax(y_pred_probs, axis=1)

# Generate confusion matrix
cm = confusion_matrix(y_true, y_pred)
report = classification_report(y_true, y_pred, target_names=class_names)

print("Classification Report:\n")
print(report)

# Plot confusion matrix
plt.figure(figsize=(16, 14))
sns.heatmap(cm, annot=False, cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5)

plt.title("Confusion Matrix - PlantLens Model")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig(os.path.join(ARTIFACT_DIR, "confusion_matrix.png"))
plt.show()

print(f"\nSaved confusion matrix to: {ARTIFACT_DIR}/confusion_matrix.png")