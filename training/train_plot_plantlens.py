# training/train_plantlens_fixed.py
import os, json, csv, random
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
#from tensorflow.keras import layers
layers = keras.layers

# =========================
# CONFIG
# =========================
DATA_ROOT = "../data/new_dataset_prepared"   # MUST contain train/, val/, test/
OUT_DIR   = "../artifacts_plantlens"  # artifacts written here

# Backbone: "large" or "small"
BACKBONE = "large"
ALPHA    = 0.75        # width multiplier (0.75 good balance; 1.0 for accuracy)
IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE  = tf.data.AUTOTUNE
SEED      = 42

# Training schedule
EPOCHS_HEAD = 6          # warm-up with frozen backbone
EPOCHS_FINE = 20         # fine-tune tail
UNFREEZE_FRACTION = 0.7  # unfreeze last 30% of layers

# Optimizers / regularization
LR_HEAD = 1e-3
LR_FINE = 5e-5
WEIGHT_DECAY = 1e-5
LABEL_SMOOTHING = 0.1    # set to 0.0 if your TF build complains

# Export options
EXPORT_FP16 = True
EXPORT_INT8 = False  # enable after validating FP16

# =========================
# SETUP
# =========================
os.makedirs(OUT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()

# =========================
# DATA LOADERS (single normalization here)
# =========================
def load_split(name: str):
    ds = keras.utils.image_dataset_from_directory(
        Path(DATA_ROOT) / name,
        labels='inferred',
        label_mode='int',
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=(name == "train"),
        seed=SEED,
        color_mode='rgb'
    )
    # Augment for train only
    augment = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
        layers.RandomBrightness(0.10),
    ], name="augment")

    def _scale(x, y):
        # SINGLE normalization: scale to [0,1] once
        return (tf.cast(x, tf.float32) / 255.0), y

    if name == "train":
        ds = ds.shuffle(2048, seed=SEED).map(
            lambda x, y: (augment(x, training=True), y),
            num_parallel_calls=AUTOTUNE
        )

    ds = ds.map(_scale, num_parallel_calls=AUTOTUNE)

    # Robustness: ignore bad files
    ds = ds.apply(tf.data.experimental.ignore_errors())
    return ds.prefetch(AUTOTUNE)

train_ds = load_split("train")
val_ds   = load_split("val")
test_ds  = load_split("test")

class_names = train_ds.class_names
num_classes = len(class_names)

# Persist labels (order is Keras' inferred order)
labels_txt = Path(OUT_DIR) / "labels.txt"
with open(labels_txt, "w") as f:
    for c in class_names:
        f.write(c + "\n")
print(f"[INFO] Wrote labels to: {labels_txt.resolve()}")

# Also save mapping as JSON
with open(Path(OUT_DIR)/"class_index.json", "w") as f:
    json.dump(class_names, f, indent=2)

# =========================
# CLASS WEIGHTS (imbalance handling)
# =========================
def count_files_per_class(root_dir: Path) -> list:
    counts = []
    base = root_dir / "train"
    for cname in class_names:
        cdir = base / cname
        n = 0
        if cdir.is_dir():
            for p in cdir.iterdir():
                if p.is_file():
                    n += 1
        counts.append(n)
    return counts

counts = count_files_per_class(Path(DATA_ROOT))
total = max(1, sum(counts))
class_weights = {i: total / (num_classes * max(1, counts[i])) for i in range(num_classes)}
print("[INFO] Classes:", class_names)
print("[INFO] Counts :", counts)
print("[INFO] Class Weights:", class_weights)

# =========================
# BACKBONE (MobileNetV3, no internal preprocessing)
# =========================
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

# =========================
# MODEL (no extra Rescaling – we already scaled in pipeline)
# =========================
inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="input")
x = backbone(inputs, training=False)
x = layers.GlobalAveragePooling2D(name="gap")(x)
x = layers.Dropout(0.35, name="drop")(x)  # a touch more dropout for overfitting
outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
model = keras.Model(inputs, outputs, name="PlantLens_MobileNetV3")
model.summary()

# =========================
# CALLBACKS
# =========================
ckpt_head = keras.callbacks.ModelCheckpoint(
    filepath=str(Path(OUT_DIR) / "ckpt_head.keras"),
    monitor="val_accuracy",
    save_best_only=True
)
ckpt_fine = keras.callbacks.ModelCheckpoint(
    filepath=str(Path(OUT_DIR) / "ckpt_fine.keras"),
    monitor="val_acc",
    save_best_only=True
)
early_head = keras.callbacks.EarlyStopping(
    monitor="val_accuracy", patience=4, restore_best_weights=True
)
early_fine = keras.callbacks.EarlyStopping(
    monitor="val_acc", patience=7, restore_best_weights=True
)
reduce_on_plateau = keras.callbacks.ReduceLROnPlateau(
    monitor="val_acc", factor=0.5, patience=3, min_lr=1e-6, verbose=1
)

# =========================
# TRAIN: WARM UP (head only)
# =========================
for layer in backbone.layers:
    layer.trainable = False

loss_head = keras.losses.SparseCategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)
opt_head  = keras.optimizers.AdamW(learning_rate=LR_HEAD, weight_decay=WEIGHT_DECAY)

model.compile(optimizer=opt_head, loss=loss_head, metrics=["accuracy"])

hist_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    class_weight=class_weights,
    callbacks=[ckpt_head, early_head],
    verbose=1
)

# =========================
# TRAIN: FINE-TUNE (unfreeze tail)
# =========================
n_layers = len(backbone.layers)
freeze_until = int(n_layers * UNFREEZE_FRACTION)
for i, layer in enumerate(backbone.layers):
    layer.trainable = (i >= freeze_until)

loss_fine = keras.losses.SparseCategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)
opt_fine  = keras.optimizers.AdamW(learning_rate=LR_FINE, weight_decay=WEIGHT_DECAY)

model.compile(
    optimizer=opt_fine,
    loss=loss_fine,
    metrics=[
        keras.metrics.SparseCategoricalAccuracy(name="acc"),
        keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3"),
    ],
)

hist_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    class_weight=class_weights,
    callbacks=[ckpt_fine, early_fine, reduce_on_plateau],
    verbose=1
)

# =========================
# EVALUATE
# =========================
res = model.evaluate(test_ds, verbose=0)
metrics = {"test_loss": float(res[0]), "test_acc": float(res[1])}
if len(res) > 2:
    metrics["test_top3"] = float(res[2])
with open(Path(OUT_DIR) / "eval.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("[INFO] Test metrics:", metrics)

# =========================
# SAVE HISTORY (for plotting later)
# =========================
def merge_histories(h1, h2):
    out = {}
    for k, v in (h1.history if h1 else {}).items():
        out[k] = list(v)
    for k, v in (h2.history if h2 else {}).items():
        out.setdefault(k, [])
        out[k].extend(list(v))
    return out

history_all = merge_histories(hist_head, hist_fine)

# Add metadata to history for better plotting context
history_with_metadata = {
    "config": {
        "backbone": BACKBONE,
        "alpha": ALPHA,
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs_head": EPOCHS_HEAD,
        "epochs_fine": EPOCHS_FINE,
        "lr_head": LR_HEAD,
        "lr_fine": LR_FINE,
        "num_classes": num_classes,
        "total_epochs": len(history_all.get("loss", []))
    },
    "history": history_all,
    "test_metrics": metrics
}

with open(Path(OUT_DIR) / "history.json", "w") as f:
    json.dump(history_with_metadata, f, indent=2)

# CSV (optional)
csv_path = Path(OUT_DIR) / "history.csv"
keys = list(history_all.keys())
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch"] + keys)
    rows = zip(*(history_all[k] for k in keys))
    for i, r in enumerate(rows, 1):
        w.writerow([i] + list(r))
print(f"[INFO] Saved training history to {csv_path.resolve()}")

# =========================
# PLOT TRAINING HISTORY
# =========================
def plot_training_history(history, out_dir, epochs_head=6):
    """
    Plot training metrics with phase separation.
    
    Args:
        history: Dictionary with training history
        out_dir: Output directory for plots
        epochs_head: Number of warm-up epochs (for visual separation)
    """
    plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
    
    # Determine which metrics are available
    has_loss = 'loss' in history
    has_acc = 'accuracy' in history or 'acc' in history
    has_top3 = 'top3' in history
    
    # Normalize metric names
    acc_key = 'accuracy' if 'accuracy' in history else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history else 'val_acc'
    
    epochs = range(1, len(history.get('loss', [])) + 1)
    
    # Create figure with subplots
    n_plots = sum([has_loss, has_acc, has_top3])
    fig, axes = plt.subplots(1, n_plots, figsize=(6*n_plots, 5))
    if n_plots == 1:
        axes = [axes]
    
    plot_idx = 0
    
    # Plot 1: Loss
    if has_loss:
        ax = axes[plot_idx]
        ax.plot(epochs, history['loss'], 'b-', label='Training Loss', linewidth=2)
        ax.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        if epochs_head > 0 and epochs_head < len(epochs):
            ax.axvline(x=epochs_head, color='gray', linestyle='--', alpha=0.7, label='Fine-tune Start')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Model Loss', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        plot_idx += 1
    
    # Plot 2: Accuracy
    if has_acc:
        ax = axes[plot_idx]
        ax.plot(epochs, history[acc_key], 'b-', label='Training Accuracy', linewidth=2)
        ax.plot(epochs, history[val_acc_key], 'r-', label='Validation Accuracy', linewidth=2)
        if epochs_head > 0 and epochs_head < len(epochs):
            ax.axvline(x=epochs_head, color='gray', linestyle='--', alpha=0.7, label='Fine-tune Start')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Model Accuracy', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        plot_idx += 1
    
    # Plot 3: Top-3 Accuracy (if available)
    if has_top3:
        ax = axes[plot_idx]
        ax.plot(epochs, history['top3'], 'b-', label='Training Top-3', linewidth=2)
        ax.plot(epochs, history['val_top3'], 'r-', label='Validation Top-3', linewidth=2)
        if epochs_head > 0 and epochs_head < len(epochs):
            ax.axvline(x=epochs_head, color='gray', linestyle='--', alpha=0.7, label='Fine-tune Start')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Top-3 Accuracy', fontsize=12)
        ax.set_title('Top-3 Accuracy', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = Path(out_dir) / "training_history.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"[INFO] Saved training plot to: {plot_path.resolve()}")
    plt.close()
    
    # Create a combined overview plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax2 = ax.twinx()
    
    # Plot loss on left axis
    line1 = ax.plot(epochs, history['loss'], 'b-', label='Training Loss', linewidth=2, alpha=0.7)
    line2 = ax.plot(epochs, history['val_loss'], 'b--', label='Validation Loss', linewidth=2, alpha=0.7)
    
    # Plot accuracy on right axis
    line3 = ax2.plot(epochs, history[acc_key], 'g-', label='Training Accuracy', linewidth=2, alpha=0.7)
    line4 = ax2.plot(epochs, history[val_acc_key], 'g--', label='Validation Accuracy', linewidth=2, alpha=0.7)
    
    if epochs_head > 0 and epochs_head < len(epochs):
        ax.axvline(x=epochs_head, color='red', linestyle='--', alpha=0.5, linewidth=2, label='Fine-tune Start')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12, color='b')
    ax2.set_ylabel('Accuracy', fontsize=12, color='g')
    ax.tick_params(axis='y', labelcolor='b')
    ax2.tick_params(axis='y', labelcolor='g')
    
    # Combine legends
    lines = line1 + line2 + line3 + line4
    labels = [l.get_label() for l in lines]
    if epochs_head > 0 and epochs_head < len(epochs):
        ax.legend(lines + [ax.get_lines()[-1]], labels + ['Fine-tune Start'], loc='center right')
    else:
        ax.legend(lines, labels, loc='center right')
    
    plt.title('Training Overview: Loss and Accuracy', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    
    combined_path = Path(out_dir) / "training_overview.png"
    plt.savefig(combined_path, dpi=300, bbox_inches='tight')
    print(f"[INFO] Saved overview plot to: {combined_path.resolve()}")
    plt.close()

# Generate plots
print("[INFO] Generating training plots...")
plot_training_history(history_all, OUT_DIR, epochs_head=EPOCHS_HEAD)

# =========================
# EXPORT TFLITE
# =========================
def export_tflite_fp16(model, out_path):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_types = [tf.float16]
    tfl = conv.convert()
    with open(out_path, "wb") as f:
        f.write(tfl)

def export_tflite_int8(model, out_path, rep_ds):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_data_gen():
        for images, _ in rep_ds.take(100):
            # images are already scaled to [0,1] in our pipeline
            yield [images]

    conv.representative_dataset = representative_data_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.uint8
    tfl = conv.convert()
    with open(out_path, "wb") as f:
        f.write(tfl)

# Write labels next to model for convenience
with open(Path(OUT_DIR) / "labels.txt", "w") as f:
    for c in class_names:
        f.write(c + "\n")

if EXPORT_FP16:
    fp16_path = Path(OUT_DIR) / "model_fp16.tflite"
    export_tflite_fp16(model, str(fp16_path))
    print("[INFO] Wrote:", fp16_path.resolve())

if EXPORT_INT8:
    rep = keras.utils.image_dataset_from_directory(
        Path(DATA_ROOT) / "train",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=SEED,
        color_mode="rgb"
    ).map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
          num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    int8_path = Path(OUT_DIR) / "model_int8.tflite"
    export_tflite_int8(model, str(int8_path), rep)
    print("[INFO] Wrote:", int8_path.resolve())

print("[INFO] Artifacts in:", Path(OUT_DIR).resolve())
print("[INFO] Training complete! Check the plots for visual analysis.")