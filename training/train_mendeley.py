#!/usr/bin/env python3
"""
MobileNetV3 Training on Mendeley Plant Dataset
Simple, production-ready training script
"""

import os
import json
import csv
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np

layers = keras.layers

# ============================================================================
# CONFIGURATION
# ============================================================================

# Data paths
DATA_ROOT = "../data/mendeley_prepared"  # Must contain train/, val/, test/
OUT_DIR = "../artifacts_mendeley"

# Model architecture
BACKBONE = "large"           # "large" or "small"
ALPHA = 0.75                 # Width multiplier
IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE

# Training
EPOCHS_WARMUP = 8            # Phase 1: Train head only
EPOCHS_FINETUNE = 20         # Phase 2: Fine-tune backbone
UNFREEZE_FRACTION = 0.7      # Unfreeze last 30%

# Optimization
LR_WARMUP = 1e-3
LR_FINETUNE = 5e-5
WEIGHT_DECAY = 2e-5
DROPOUT_RATE = 0.4
L2_REG = 1e-4
LABEL_SMOOTHING = 0.15

# Export
EXPORT_TFLITE = True

# ============================================================================
# SETUP
# ============================================================================

os.makedirs(OUT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()

print("=" * 80)
print("MOBILENETV3 TRAINING - MENDELEY PLANT DATASET")
print("=" * 80)
print(f"\nTensorFlow: {tf.__version__}")
print(f"Data: {DATA_ROOT}")
print(f"Output: {OUT_DIR}")

# ============================================================================
# DATA LOADING
# ============================================================================

def create_dataset(split_name, augment=False):
    """Create dataset with preprocessing"""
    
    ds = keras.utils.image_dataset_from_directory(
        Path(DATA_ROOT) / split_name,
        labels='inferred',
        label_mode='int',
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=(split_name == "train"),
        seed=SEED,
        color_mode='rgb'
    )
    
    # Augmentation
    if augment:
        augment_layers = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
            layers.RandomBrightness(0.15),
            layers.RandomTranslation(0.1, 0.1),
        ])
        ds = ds.map(
            lambda x, y: (augment_layers(x, training=True), y),
            num_parallel_calls=AUTOTUNE
        )
    
    # Normalize to [0, 1]
    ds = ds.map(
        lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
        num_parallel_calls=AUTOTUNE
    )
    
    ds = ds.apply(tf.data.experimental.ignore_errors())
    return ds.prefetch(AUTOTUNE)

print("\n" + "-" * 80)
print("LOADING DATASETS")
print("-" * 80)

# Get class names first
train_ds_raw = keras.utils.image_dataset_from_directory(
    Path(DATA_ROOT) / "train",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    seed=SEED
)

class_names = train_ds_raw.class_names
num_classes = len(class_names)

print(f"Classes: {num_classes}")
print(f"Class names: {', '.join(class_names[:5])}...")

# Create datasets
train_ds = create_dataset("train", augment=True)
val_ds = create_dataset("val", augment=False)
test_ds = create_dataset("test", augment=False)

# Save labels
labels_file = Path(OUT_DIR) / "labels.txt"
with open(labels_file, 'w') as f:
    for name in class_names:
        f.write(name + '\n')
print(f"Saved: {labels_file}")

# ============================================================================
# CLASS WEIGHTS
# ============================================================================

def compute_class_weights(data_dir, class_names):
    """Compute class weights for imbalance"""
    counts = []
    train_dir = Path(data_dir) / "train"
    
    for class_name in class_names:
        class_dir = train_dir / class_name
        if class_dir.exists():
            count = sum(1 for f in class_dir.iterdir() if f.is_file())
            counts.append(count)
        else:
            counts.append(0)
    
    total = sum(counts)
    weights = {i: total / (num_classes * max(1, count)) 
               for i, count in enumerate(counts)}
    
    return weights, counts

class_weights, counts = compute_class_weights(DATA_ROOT, class_names)
print(f"Total images: {sum(counts)}")
print(f"Per class: min={min(counts)}, max={max(counts)}, avg={sum(counts)//len(counts)}")

# ============================================================================
# MODEL
# ============================================================================

print("\n" + "-" * 80)
print("BUILDING MODEL")
print("-" * 80)

# Load backbone
if BACKBONE.lower() == "large":
    backbone = tf.keras.applications.MobileNetV3Large(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        alpha=ALPHA,
        weights="imagenet",
        include_preprocessing=False,
        pooling=None,
    )
else:
    backbone = tf.keras.applications.MobileNetV3Small(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        alpha=ALPHA,
        weights="imagenet",
        include_preprocessing=False,
        pooling=None,
    )

# Build model
inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="input")
x = backbone(inputs, training=False)
x = layers.GlobalAveragePooling2D(name="gap")(x)
x = layers.Dropout(DROPOUT_RATE, name="drop1")(x)
x = layers.Dense(
    256,
    activation="relu",
    kernel_regularizer=keras.regularizers.l2(L2_REG),
    name="fc1"
)(x)
x = layers.Dropout(DROPOUT_RATE * 0.5, name="drop2")(x)
outputs = layers.Dense(
    num_classes,
    activation="softmax",
    kernel_regularizer=keras.regularizers.l2(L2_REG),
    name="predictions"
)(x)

model = keras.Model(inputs, outputs, name="PlantLens_Mendeley")

print(f"Model: {model.name}")
print(f"Parameters: {model.count_params():,}")
print(f"Backbone: MobileNetV3-{BACKBONE.capitalize()}")

# ============================================================================
# CALLBACKS
# ============================================================================

callbacks_warmup = [
    keras.callbacks.ModelCheckpoint(
        Path(OUT_DIR) / "checkpoint_warmup.keras",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
        verbose=1
    )
]

callbacks_finetune = [
    keras.callbacks.ModelCheckpoint(
        Path(OUT_DIR) / "checkpoint_best.keras",
        monitor="val_acc",
        save_best_only=True,
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_acc",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_acc",
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

# ============================================================================
# PHASE 1: WARM-UP
# ============================================================================

print("\n" + "=" * 80)
print("PHASE 1: WARM-UP (Frozen Backbone)")
print("=" * 80)

for layer in backbone.layers:
    layer.trainable = False

trainable = sum([tf.size(w).numpy() for w in model.trainable_weights])
print(f"Trainable parameters: {trainable:,}")

# Compile
try:
    loss_fn = keras.losses.SparseCategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)
    print(f"Label smoothing: {LABEL_SMOOTHING}")
except TypeError:
    loss_fn = keras.losses.SparseCategoricalCrossentropy()
    print("Label smoothing: not supported")

optimizer = keras.optimizers.AdamW(learning_rate=LR_WARMUP, weight_decay=WEIGHT_DECAY)
model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

# Train
history_warmup = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_WARMUP,
    class_weight=class_weights,
    callbacks=callbacks_warmup,
    verbose=1
)

# ============================================================================
# PHASE 2: FINE-TUNING
# ============================================================================

print("\n" + "=" * 80)
print("PHASE 2: FINE-TUNING (Partial Unfreeze)")
print("=" * 80)

n_layers = len(backbone.layers)
freeze_until = int(n_layers * UNFREEZE_FRACTION)

for i, layer in enumerate(backbone.layers):
    layer.trainable = (i >= freeze_until)

trainable = sum([tf.size(w).numpy() for w in model.trainable_weights])
print(f"Unfrozen layers: {n_layers - freeze_until}/{n_layers}")
print(f"Trainable parameters: {trainable:,}")

# Recompile
try:
    loss_fn = keras.losses.SparseCategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)
except TypeError:
    loss_fn = keras.losses.SparseCategoricalCrossentropy()

optimizer = keras.optimizers.AdamW(learning_rate=LR_FINETUNE, weight_decay=WEIGHT_DECAY)

model.compile(
    optimizer=optimizer,
    loss=loss_fn,
    metrics=[
        keras.metrics.SparseCategoricalAccuracy(name="acc"),
        keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3")
    ]
)

# Train
history_finetune = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINETUNE,
    class_weight=class_weights,
    callbacks=callbacks_finetune,
    verbose=1
)

# ============================================================================
# EVALUATION
# ============================================================================

print("\n" + "=" * 80)
print("EVALUATION")
print("=" * 80)

# Detailed evaluation
all_probs = []
all_labels = []

print("Computing predictions...")
for images, labels in test_ds:
    probs = model.predict(images, verbose=0)
    all_probs.extend(probs)
    all_labels.extend(labels.numpy())

all_probs = np.array(all_probs)
all_labels = np.array(all_labels)
all_preds = np.argmax(all_probs, axis=1)
all_confidences = np.max(all_probs, axis=1)

# Metrics
results = model.evaluate(test_ds, verbose=0)
correct = (all_preds == all_labels)

metrics = {
    "test_loss": float(results[0]),
    "test_accuracy": float(results[1]),
    "test_top3": float(results[2]) if len(results) > 2 else None,
    "avg_confidence": float(np.mean(all_confidences)),
    "confidence_correct": float(np.mean(all_confidences[correct])),
    "confidence_wrong": float(np.mean(all_confidences[~correct])) if (~correct).any() else 0.0,
    "over_95pct": float(np.mean(all_confidences > 0.95) * 100),
    "over_99pct": float(np.mean(all_confidences > 0.99) * 100),
}

print(f"\nTest Accuracy: {metrics['test_accuracy']:.4f}")
print(f"Test Loss: {metrics['test_loss']:.4f}")
if metrics['test_top3']:
    print(f"Top-3 Accuracy: {metrics['test_top3']:.4f}")

print(f"\nConfidence:")
print(f"  Average: {metrics['avg_confidence']:.4f}")
print(f"  Correct: {metrics['confidence_correct']:.4f}")
print(f"  Wrong: {metrics['confidence_wrong']:.4f}")
print(f"  >95%: {metrics['over_95pct']:.1f}%")
print(f"  >99%: {metrics['over_99pct']:.1f}%")

if metrics['over_99pct'] > 50:
    print("\n⚠️  Model is overconfident - use threshold 0.85 at inference")

# Save metrics
with open(Path(OUT_DIR) / "metrics.json", 'w') as f:
    json.dump(metrics, f, indent=2)

# ============================================================================
# SAVE HISTORY
# ============================================================================

def merge_histories(h1, h2):
    out = {}
    for k, v in (h1.history if h1 else {}).items():
        out[k] = list(v)
    for k, v in (h2.history if h2 else {}).items():
        out.setdefault(k, [])
        out[k].extend(list(v))
    return out

history_all = merge_histories(history_warmup, history_finetune)

# JSON
with open(Path(OUT_DIR) / "history.json", 'w') as f:
    json.dump({
        "config": {
            "backbone": BACKBONE,
            "alpha": ALPHA,
            "num_classes": num_classes,
            "epochs_warmup": EPOCHS_WARMUP,
            "epochs_finetune": EPOCHS_FINETUNE,
        },
        "history": history_all,
        "metrics": metrics
    }, f, indent=2)

# CSV
csv_path = Path(OUT_DIR) / "history.csv"
keys = list(history_all.keys())
with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["epoch"] + keys)
    for i, row in enumerate(zip(*[history_all[k] for k in keys]), 1):
        writer.writerow([i] + list(row))

print(f"\nSaved: {csv_path}")

# ============================================================================
# PLOTS
# ============================================================================

print("\nGenerating plots...")

acc_key = 'accuracy' if 'accuracy' in history_all else 'acc'
val_acc_key = 'val_accuracy' if 'val_accuracy' in history_all else 'val_acc'
epochs = range(1, len(history_all['loss']) + 1)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Loss
axes[0, 0].plot(epochs, history_all['loss'], 'b-', label='Train', linewidth=2)
axes[0, 0].plot(epochs, history_all['val_loss'], 'r-', label='Val', linewidth=2)
axes[0, 0].axvline(x=EPOCHS_WARMUP, color='gray', linestyle='--', alpha=0.5)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Loss')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Accuracy
axes[0, 1].plot(epochs, history_all[acc_key], 'b-', label='Train', linewidth=2)
axes[0, 1].plot(epochs, history_all[val_acc_key], 'r-', label='Val', linewidth=2)
axes[0, 1].axvline(x=EPOCHS_WARMUP, color='gray', linestyle='--', alpha=0.5)
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].set_title('Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

# Confidence
axes[1, 0].bar(['Correct', 'Wrong', 'Avg'],
               [metrics['confidence_correct'], metrics['confidence_wrong'], metrics['avg_confidence']],
               color=['green', 'red', 'blue'], alpha=0.7)
axes[1, 0].axhline(y=0.85, color='orange', linestyle='--')
axes[1, 0].set_ylabel('Confidence')
axes[1, 0].set_title('Confidence Distribution')
axes[1, 0].set_ylim([0, 1])
axes[1, 0].grid(alpha=0.3, axis='y')

# High confidence
axes[1, 1].bar(['>95%', '>99%'],
               [metrics['over_95pct'], metrics['over_99pct']],
               color=['orange', 'red'], alpha=0.7)
axes[1, 1].set_ylabel('Percentage (%)')
axes[1, 1].set_title('High Confidence')
axes[1, 1].set_ylim([0, 100])
axes[1, 1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plot_path = Path(OUT_DIR) / "training_plots.png"
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"Saved: {plot_path}")
plt.close()

# ============================================================================
# EXPORT TFLITE
# ============================================================================

if EXPORT_TFLITE:
    print("\n" + "-" * 80)
    print("EXPORTING TFLITE")
    print("-" * 80)
    
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        
        tflite_path = Path(OUT_DIR) / "model.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        size_mb = tflite_path.stat().st_size / (1024 * 1024)
        print(f"✓ TFLite: {tflite_path} ({size_mb:.2f} MB)")
    except Exception as e:
        print(f"⚠️  Export failed: {e}")
        print(f"   Checkpoint saved: checkpoint_best.keras")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("TRAINING COMPLETE!")
print("=" * 80)

print(f"\nResults:")
print(f"  Accuracy: {metrics['test_accuracy']:.2%}")
print(f"  Loss: {metrics['test_loss']:.4f}")
print(f"  Confidence: {metrics['avg_confidence']:.2%}")

print(f"\nArtifacts: {Path(OUT_DIR).resolve()}")
print(f"\nFiles:")
print(f"  - checkpoint_best.keras (model)")
print(f"  - model.tflite (mobile)")
print(f"  - labels.txt (classes)")
print(f"  - metrics.json (results)")
print(f"  - history.json (training)")
print(f"  - training_plots.png (visualizations)")

print("\n" + "=" * 80)
print("NEXT: Test with inference_plantlens.py")
print("=" * 80)