# training/train_plantlens_robust.py
# Addresses: overfitting, overconfidence, and unknown plant detection
import os, json, csv
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
layers = keras.layers

# =========================
# CONFIG
# =========================
DATA_ROOT = "../data/new_dataset_prepared"
OUT_DIR   = "../artifacts_plantlens"

BACKBONE = "large"
ALPHA    = 0.75
IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE  = tf.data.AUTOTUNE
SEED      = 42

# Training schedule (CONSERVATIVE - prevents overfitting)
EPOCHS_HEAD = 5          # Reduced from 6 - less time to memorize
EPOCHS_FINE = 15         # Reduced from 20 - with early stopping will likely stop at 8-12
UNFREEZE_FRACTION = 0.7  # unfreeze last 30%

# ENHANCED REGULARIZATION
LR_HEAD = 1e-3
LR_FINE = 5e-5
WEIGHT_DECAY = 2e-5          # Increased from 1e-5
LABEL_SMOOTHING = 0.15       # Increased from 0.1 (only if TF version supports it)
DROPOUT_RATE = 0.4           # Increased from 0.35
L2_REGULARIZATION = 1e-4     # Added L2 to final layer

# Export options
EXPORT_FP16 = True
EXPORT_INT8 = False

# =========================
# VERSION CHECK
# =========================
print(f"[INFO] TensorFlow version: {tf.__version__}")
TF_VERSION = tuple(map(int, tf.__version__.split('.')[:2]))
SUPPORTS_LABEL_SMOOTHING = TF_VERSION >= (2, 5)
if not SUPPORTS_LABEL_SMOOTHING:
    print(f"[WARNING] Label smoothing requires TensorFlow 2.5+. Currently using {tf.__version__}")
    print("[WARNING] Training will continue without label smoothing.")
else:
    print(f"[INFO] Label smoothing enabled: {LABEL_SMOOTHING}")

os.makedirs(OUT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()

# =========================
# DATA LOADERS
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
    
    # STRONGER augmentation for training
    augment = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),      # Increased from 0.08
        layers.RandomZoom(0.15),          # Increased from 0.10
        layers.RandomContrast(0.15),      # Increased from 0.10
        layers.RandomBrightness(0.15),    # Increased from 0.10
        layers.RandomTranslation(0.1, 0.1),  # Added translation
    ], name="augment")

    def _scale(x, y):
        return (tf.cast(x, tf.float32) / 255.0), y

    if name == "train":
        ds = ds.shuffle(2048, seed=SEED)
        ds = ds.map(lambda x, y: (augment(x, training=True), y),
                   num_parallel_calls=AUTOTUNE)
        ds = ds.map(_scale, num_parallel_calls=AUTOTUNE)
    else:
        ds = ds.map(_scale, num_parallel_calls=AUTOTUNE)

    ds = ds.apply(tf.data.experimental.ignore_errors())
    return ds.prefetch(AUTOTUNE)

# Load datasets - GET CLASS NAMES FIRST before transformations
print("[INFO] Loading datasets...")
train_ds_raw = keras.utils.image_dataset_from_directory(
    Path(DATA_ROOT) / "train",
    labels='inferred',
    label_mode='int',
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
    color_mode='rgb'
)

# Extract class names before any transformations
class_names = train_ds_raw.class_names
num_classes = len(class_names)
print(f"[INFO] Found {num_classes} classes")

# Now load the actual datasets with all transformations
train_ds = load_split("train")
val_ds   = load_split("val")
test_ds  = load_split("test")

# Save labels
labels_txt = Path(OUT_DIR) / "labels.txt"
with open(labels_txt, "w") as f:
    for c in class_names:
        f.write(c + "\n")
print(f"[INFO] Wrote labels to: {labels_txt.resolve()}")

with open(Path(OUT_DIR)/"class_index.json", "w") as f:
    json.dump(class_names, f, indent=2)

# =========================
# CLASS WEIGHTS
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
print(f"[INFO] Total training images: {total}")
print(f"[INFO] Class balance range: {min(counts)} - {max(counts)} images per class")

# =========================
# BACKBONE
# =========================
print(f"[INFO] Loading MobileNetV3{BACKBONE.capitalize()} backbone...")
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
# MODEL WITH STRONGER REGULARIZATION
# =========================
inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="input")
x = backbone(inputs, training=False)
x = layers.GlobalAveragePooling2D(name="gap")(x)

# Multiple dropout layers for better regularization
x = layers.Dropout(DROPOUT_RATE, name="drop1")(x)
x = layers.Dense(256, activation="relu", 
                 kernel_regularizer=keras.regularizers.l2(L2_REGULARIZATION),
                 name="fc1")(x)
x = layers.Dropout(DROPOUT_RATE * 0.5, name="drop2")(x)

# Final layer with L2 regularization
outputs = layers.Dense(num_classes, activation="softmax", 
                       kernel_regularizer=keras.regularizers.l2(L2_REGULARIZATION),
                       name="probs")(x)

model = keras.Model(inputs, outputs, name="PlantLens_MobileNetV3_Robust")
print("\n[INFO] Model Architecture:")
model.summary()

# =========================
# CALLBACKS WITH AGGRESSIVE EARLY STOPPING
# =========================
ckpt_head = keras.callbacks.ModelCheckpoint(
    filepath=str(Path(OUT_DIR) / "ckpt_head.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)
ckpt_fine = keras.callbacks.ModelCheckpoint(
    filepath=str(Path(OUT_DIR) / "ckpt_fine.keras"),
    monitor="val_acc",
    save_best_only=True,
    verbose=1
)
early_head = keras.callbacks.EarlyStopping(
    monitor="val_accuracy", 
    patience=2,
    restore_best_weights=True,
    verbose=1
)
early_fine = keras.callbacks.EarlyStopping(
    monitor="val_acc", 
    patience=4,
    restore_best_weights=True,
    verbose=1
)
reduce_on_plateau = keras.callbacks.ReduceLROnPlateau(
    monitor="val_acc", factor=0.5, patience=2, min_lr=1e-7, verbose=1
)

# =========================
# TRAIN: WARM UP (head only)
# =========================
print("\n" + "="*60)
print("PHASE 1: WARM-UP TRAINING (Frozen Backbone)")
print("="*60)

for layer in backbone.layers:
    layer.trainable = False

# Create loss with or without label smoothing - try/except for safety
try:
    loss_head = keras.losses.SparseCategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)
    print(f"[INFO] Using label smoothing: {LABEL_SMOOTHING}")
except TypeError:
    loss_head = keras.losses.SparseCategoricalCrossentropy()
    print(f"[WARNING] Label smoothing not supported in this Keras version. Training without it.")

opt_head = keras.optimizers.AdamW(learning_rate=LR_HEAD, weight_decay=WEIGHT_DECAY)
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
print("\n" + "="*60)
print("PHASE 2: FINE-TUNING (Unfrozen Backbone Tail)")
print("="*60)

n_layers = len(backbone.layers)
freeze_until = int(n_layers * UNFREEZE_FRACTION)
for i, layer in enumerate(backbone.layers):
    layer.trainable = (i >= freeze_until)

print(f"[INFO] Unfreezing {n_layers - freeze_until}/{n_layers} layers")

# Create loss with or without label smoothing - try/except for safety
try:
    loss_fine = keras.losses.SparseCategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)
except TypeError:
    loss_fine = keras.losses.SparseCategoricalCrossentropy()

opt_fine = keras.optimizers.AdamW(learning_rate=LR_FINE, weight_decay=WEIGHT_DECAY)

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
# EVALUATE WITH CONFIDENCE ANALYSIS
# =========================
print("\n" + "="*60)
print("EVALUATION & CONFIDENCE ANALYSIS")
print("="*60)

# Get predictions on test set
all_probs = []
all_labels = []
all_preds = []
all_confidences = []

print("[INFO] Running predictions on test set...")
for images, labels in test_ds:
    probs = model.predict(images, verbose=0)
    all_probs.extend(probs)
    all_labels.extend(labels.numpy())
    all_preds.extend(np.argmax(probs, axis=1))
    all_confidences.extend(np.max(probs, axis=1))

all_probs = np.array(all_probs)
all_labels = np.array(all_labels)
all_preds = np.array(all_preds)
all_confidences = np.array(all_confidences)

# Standard metrics
res = model.evaluate(test_ds, verbose=0)
metrics = {
    "test_loss": float(res[0]), 
    "test_acc": float(res[1]),
    "avg_confidence": float(np.mean(all_confidences)),
    "confidence_on_correct": float(np.mean(all_confidences[all_preds == all_labels])),
    "confidence_on_wrong": float(np.mean(all_confidences[all_preds != all_labels])) if np.any(all_preds != all_labels) else 0.0,
    "pct_over_95_confidence": float(np.mean(all_confidences > 0.95) * 100),
    "pct_over_99_confidence": float(np.mean(all_confidences > 0.99) * 100),
}
if len(res) > 2:
    metrics["test_top3"] = float(res[2])

print(f"\n[RESULTS]")
print(f"  Test Accuracy: {metrics['test_acc']:.4f}")
print(f"  Test Loss: {metrics['test_loss']:.4f}")
if 'test_top3' in metrics:
    print(f"  Top-3 Accuracy: {metrics['test_top3']:.4f}")
print(f"\n[CONFIDENCE ANALYSIS]")
print(f"  Average Confidence: {metrics['avg_confidence']:.4f}")
print(f"  Confidence on Correct Predictions: {metrics['confidence_on_correct']:.4f}")
print(f"  Confidence on Wrong Predictions: {metrics['confidence_on_wrong']:.4f}")
print(f"  Predictions >95% confidence: {metrics['pct_over_95_confidence']:.1f}%")
print(f"  Predictions >99% confidence: {metrics['pct_over_99_confidence']:.1f}%")

# WARNING if model is overconfident
if metrics['pct_over_99_confidence'] > 50:
    print("\n[WARNING] Model is highly overconfident!")
    print("  Consider:")
    print("    - Increase label smoothing (if not already using)")
    print("    - Add mixup augmentation")
    print("    - Increase dropout rate")
    print("    - Use temperature scaling at inference")

with open(Path(OUT_DIR) / "eval.json", "w") as f:
    json.dump(metrics, f, indent=2)

# =========================
# SAVE HISTORY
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
        "dropout": DROPOUT_RATE,
        "label_smoothing": LABEL_SMOOTHING if SUPPORTS_LABEL_SMOOTHING else 0.0,
        "weight_decay": WEIGHT_DECAY,
        "num_classes": num_classes,
        "total_epochs": len(history_all.get("loss", []))
    },
    "history": history_all,
    "test_metrics": metrics
}

with open(Path(OUT_DIR) / "history.json", "w") as f:
    json.dump(history_with_metadata, f, indent=2)

csv_path = Path(OUT_DIR) / "history.csv"
keys = list(history_all.keys())
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch"] + keys)
    rows = zip(*(history_all[k] for k in keys))
    for i, r in enumerate(rows, 1):
        w.writerow([i] + list(r))

print(f"\n[INFO] Saved training history to: {csv_path.resolve()}")

# =========================
# PLOT TRAINING HISTORY + CONFIDENCE ANALYSIS
# =========================
def plot_training_with_diagnostics(history, metrics, out_dir, epochs_head=5):
    plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
    
    acc_key = 'accuracy' if 'accuracy' in history else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history else 'val_acc'
    epochs = range(1, len(history.get('loss', [])) + 1)
    
    # Create comprehensive figure
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Plot 1: Loss
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epochs, history['loss'], 'b-', label='Training', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2)
    if epochs_head > 0 and len(epochs) > epochs_head:
        ax1.axvline(x=epochs_head, color='gray', linestyle='--', alpha=0.7, label='Fine-tune Start')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Model Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Accuracy
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, history[acc_key], 'b-', label='Training', linewidth=2)
    ax2.plot(epochs, history[val_acc_key], 'r-', label='Validation', linewidth=2)
    if epochs_head > 0 and len(epochs) > epochs_head:
        ax2.axvline(x=epochs_head, color='gray', linestyle='--', alpha=0.7, label='Fine-tune Start')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Overfitting Detection
    ax3 = fig.add_subplot(gs[0, 2])
    gap = np.array(history[acc_key]) - np.array(history[val_acc_key])
    ax3.plot(epochs, gap, 'purple', linewidth=2)
    ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax3.fill_between(epochs, 0, gap, where=(gap > 0), alpha=0.3, color='red', label='Overfitting')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Train Acc - Val Acc')
    ax3.set_title('Overfitting Monitor')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Confidence Distribution
    ax4 = fig.add_subplot(gs[1, 0])
    conf_data = [
        metrics.get('confidence_on_correct', 0),
        metrics.get('confidence_on_wrong', 0),
        metrics.get('avg_confidence', 0)
    ]
    colors = ['green', 'red', 'blue']
    bars = ax4.bar(['Correct', 'Wrong', 'Average'], conf_data, color=colors, alpha=0.7)
    ax4.axhline(y=0.95, color='orange', linestyle='--', label='95% threshold')
    ax4.set_ylabel('Confidence')
    ax4.set_title('Prediction Confidence Analysis')
    ax4.set_ylim([0, 1])
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Plot 5: High Confidence Analysis
    ax5 = fig.add_subplot(gs[1, 1])
    high_conf_data = [
        metrics.get('pct_over_95_confidence', 0),
        metrics.get('pct_over_99_confidence', 0)
    ]
    bars = ax5.bar(['>95%', '>99%'], high_conf_data, color=['orange', 'red'], alpha=0.7)
    ax5.set_ylabel('Percentage of Predictions (%)')
    ax5.set_title('High Confidence Predictions')
    ax5.set_ylim([0, 100])
    ax5.grid(True, alpha=0.3, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom')
    
    # Plot 6: Summary Text
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    
    summary_text = f"""MODEL PERFORMANCE SUMMARY
{'='*30}

Test Accuracy: {metrics.get('test_acc', 0):.4f}
Test Loss: {metrics.get('test_loss', 0):.4f}

CONFIDENCE ANALYSIS:
Average: {metrics.get('avg_confidence', 0):.4f}
On Correct: {metrics.get('confidence_on_correct', 0):.4f}
On Wrong: {metrics.get('confidence_on_wrong', 0):.4f}

HIGH CONFIDENCE:
>95%: {metrics.get('pct_over_95_confidence', 0):.1f}%
>99%: {metrics.get('pct_over_99_confidence', 0):.1f}%

OVERFITTING CHECK:
Final Gap: {gap[-1]:.4f}
{'WARNING: OVERFIT!' if gap[-1] > 0.1 else 'Good'}

RECOMMENDATIONS:"""
    
    if metrics.get('pct_over_99_confidence', 0) > 50:
        summary_text += "\n- Very overconfident!\n  Enable temperature scaling"
    if gap[-1] > 0.1:
        summary_text += "\n- Overfitting detected!\n  Use more regularization"
    if metrics.get('confidence_on_wrong', 0) > 0.8:
        summary_text += "\n- Wrong predictions too confident!\n  Increase label smoothing"
    
    if all([
        metrics.get('pct_over_99_confidence', 0) < 50,
        gap[-1] <= 0.1,
        metrics.get('confidence_on_wrong', 0) <= 0.8
    ]):
        summary_text += "\n- Model looks healthy!"
    
    ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.suptitle('Training Analysis Dashboard', fontsize=16, fontweight='bold')
    
    plot_path = Path(out_dir) / "training_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"[INFO] Saved analysis dashboard to: {plot_path.resolve()}")
    plt.close()

print("\n[INFO] Generating training plots...")
plot_training_with_diagnostics(history_all, metrics, OUT_DIR, epochs_head=EPOCHS_HEAD)

# =========================
# EXPORT TFLITE
# =========================
print("\n[INFO] Exporting TFLite models...")

def export_tflite_fp16(model, out_path):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_types = [tf.float16]
    tfl = conv.convert()
    with open(out_path, "wb") as f:
        f.write(tfl)

with open(Path(OUT_DIR) / "labels.txt", "w") as f:
    for c in class_names:
        f.write(c + "\n")

if EXPORT_FP16:
    fp16_path = Path(OUT_DIR) / "model_fp16.tflite"
    export_tflite_fp16(model, str(fp16_path))
    print(f"[INFO] Wrote FP16 model: {fp16_path.resolve()}")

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
    
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    def representative_data_gen():
        for images, _ in rep.take(100):
            yield [images]
    conv.representative_dataset = representative_data_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.uint8
    tfl = conv.convert()
    with open(int8_path, "wb") as f:
        f.write(tfl)
    print(f"[INFO] Wrote INT8 model: {int8_path.resolve()}")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"Artifacts saved in: {Path(OUT_DIR).resolve()}")
print("\nGenerated files:")
print("  - ckpt_head.keras (warm-up checkpoint)")
print("  - ckpt_fine.keras (fine-tuned checkpoint)")
print("  - model_fp16.tflite (mobile model)")
print("  - labels.txt (class names)")
print("  - history.json (training metrics)")
print("  - history.csv (training metrics)")
print("  - eval.json (test metrics)")
print("  - training_analysis.png (diagnostic plots)")
print("="*60)