import os
import json

# Make TF a bit quieter
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# Use legacy Keras optimizers (better on Apple Silicon)
os.environ["TF_USE_LEGACY_KERAS_OPTIMIZERS"] = "1"

import tensorflow as tf
from tensorflow import keras

layers = keras.layers

# OPTIONAL: Disable GPU / Metal to avoid Metal plugin crashes.
# Comment these 3 lines if you want to try GPU again later.
try:
    tf.config.set_visible_devices([], "GPU")
    print("Using CPU only (Metal GPU disabled to avoid Metal remapper bugs).")
except Exception as e:
    print("Could not change visible devices:", e)

# =========================
# CONFIG
# =========================
# Root folder that contains: train/ , val/ , test/ (each with class subfolders)
DATA_ROOT = "../data/plantlens_dataset_prepared"   # <-- change if needed

# Where to save models, labels, history, etc.
OUT_DIR = "../artifacts_mnet_plantlens"
os.makedirs(OUT_DIR, exist_ok=True)

BACKBONE = "large"     # "large" or "small" for MobileNetV3
ALPHA    = 0.75
IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE  = tf.data.AUTOTUNE

# Training schedule
EPOCHS_HEAD = 6        # warm-up with backbone frozen
EPOCHS_FINE = 16       # fine-tune after unfreezing tail
FINE_TUNE_AT_FRACTION = 0.7  # unfreeze last 30% of backbone layers

# Optimizer learning rates
LR_HEAD = 1e-3
LR_FINE = 5e-5

# Export options
EXPORT_FP16 = True
EXPORT_INT8 = False  # keep False until you're happy with FP16


# =========================
# DATA LOADERS
# =========================
def load_split(name: str):
    """Load train/val/test splits from directory."""
    return keras.utils.image_dataset_from_directory(
        os.path.join(DATA_ROOT, name),
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=(name == "train"),
    )

train_ds = load_split("train")
val_ds   = load_split("val")
test_ds  = load_split("test")

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)
print("Num classes:", num_classes)

# Save labels.txt (order must match Keras index)
labels_path = os.path.join(OUT_DIR, "labels.txt")
with open(labels_path, "w") as f:
    for c in class_names:
        f.write(c + "\n")
print("Wrote labels to:", labels_path)

# Data augmentation (applied only on train)
augment = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
        layers.RandomBrightness(0.10),
    ],
    name="augment",
)

def add_pipeline(ds, training=False):
    """
    Add caching, prefetching, and (optionally) augmentation.
    NOTE: We do NOT divide by 255 here. Normalisation is handled
    by a Rescaling layer inside the model.
    """
    if training:
        ds = ds.shuffle(2048).map(
            lambda x, y: (augment(x), y),
            num_parallel_calls=AUTOTUNE,
        )
    ds = ds.cache().prefetch(AUTOTUNE)
    return ds

train_ds = add_pipeline(train_ds, training=True)
val_ds   = add_pipeline(val_ds, training=False)
test_ds  = add_pipeline(test_ds, training=False)


# =========================
# CLASS WEIGHTS (handle imbalance)
# =========================
def compute_class_counts(root):
    counts = [0] * num_classes
    base = os.path.join(root, "train")
    for i, cname in enumerate(class_names):
        cdir = os.path.join(base, cname)
        if os.path.isdir(cdir):
            counts[i] = sum(1 for _ in os.scandir(cdir) if _.is_file())
    return counts

counts = compute_class_counts(DATA_ROOT)
total = max(1, sum(counts))
class_weights = {i: total / (num_classes * max(1, counts[i])) for i in range(num_classes)}

print("Counts:", counts)
print("Class Weights:", class_weights)


# =========================
# BACKBONE (MobileNetV3)
# =========================
if BACKBONE == "large":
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
# MODEL DEFINITION
# =========================
inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="input")
# Single normalisation: do NOT divide by 255 in the dataset pipeline
x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
x = backbone(x, training=False)
x = layers.GlobalAveragePooling2D(name="gap")(x)
x = layers.Dropout(0.25, name="drop")(x)
outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

model = keras.Model(inputs, outputs, name="mobilenetv3_plantlens")
model.summary()

# =========================
# PHASE 1: Train classification head (backbone frozen)
# =========================
for layer in backbone.layers:
    layer.trainable = False

loss_fn = keras.losses.SparseCategoricalCrossentropy()

# Use legacy Adam (better on Apple Silicon, avoids some graph weirdness)
opt_head = keras.optimizers.legacy.Adam(
    learning_rate=LR_HEAD,
)

model.compile(
    optimizer=opt_head,
    loss=loss_fn,
    metrics=[
        keras.metrics.SparseCategoricalAccuracy(name="acc"),
        keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3"),
    ],
)

cb_head = [
    keras.callbacks.ModelCheckpoint(
        os.path.join(OUT_DIR, "ckpt_head.keras"),
        monitor="val_acc",
        save_best_only=True,
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_acc",
        patience=4,
        restore_best_weights=True,
    ),
]

print("\n=== PHASE 1: Training head only ===\n")
history_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    class_weight=class_weights,
    callbacks=cb_head,
)

# =========================
# PHASE 2: Fine-tune backbone tail
# =========================
n_layers = len(backbone.layers)
freeze_until = int(n_layers * FINE_TUNE_AT_FRACTION)
print(f"Backbone layers: {n_layers}, freezing up to layer index {freeze_until}")

for i, layer in enumerate(backbone.layers):
    layer.trainable = (i >= freeze_until)

opt_fine = keras.optimizers.legacy.Adam(
    learning_rate=LR_FINE,
)

model.compile(
    optimizer=opt_fine,
    loss=loss_fn,
    metrics=[
        keras.metrics.SparseCategoricalAccuracy(name="acc"),
        keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3"),
    ],
)

cb_fine = [
    keras.callbacks.ModelCheckpoint(
        os.path.join(OUT_DIR, "ckpt_fine.keras"),
        monitor="val_acc",
        save_best_only=True,
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_acc",
        patience=6,
        restore_best_weights=True,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_acc",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    ),
]

print("\n=== PHASE 2: Fine-tuning ===\n")
history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    class_weight=class_weights,
    callbacks=cb_fine,
)

# =========================
# MERGE & SAVE TRAINING HISTORY
# =========================
combined_history = {}

# Phase 1 history (head training)
for key, values in history_head.history.items():
    # Ensure everything is a plain Python float (not numpy.float32)
    combined_history[key] = [float(v) for v in values]

# Phase 2 history (fine-tuning)
for key, values in history_fine.history.items():
    if key in combined_history:
        combined_history[key].extend(float(v) for v in values)
    else:
        combined_history[key] = [float(v) for v in values]

history_path = os.path.join(OUT_DIR, "history.json")
with open(history_path, "w") as f:
    json.dump(combined_history, f, indent=2)

print("Saved combined training history to:", history_path)

# =========================
# EVALUATE ON TEST SET
# =========================
res = model.evaluate(test_ds, verbose=0)
metrics = {
    "test_loss": float(res[0]),
    "test_acc": float(res[1]),
}
if len(res) > 2:
    metrics["test_top3"] = float(res[2])

eval_path = os.path.join(OUT_DIR, "eval.json")
with open(eval_path, "w") as f:
    json.dump(metrics, f, indent=2)
print("Test metrics:", metrics)
print("Saved eval metrics to:", eval_path)

# =========================
# EXPORT TFLITE
# =========================
def export_tflite_fp16(keras_model, out_path):
    conv = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_types = [tf.float16]
    tfl = conv.convert()
    with open(out_path, "wb") as f:
        f.write(tfl)

def export_tflite_int8(keras_model, out_path, rep_ds):
    conv = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_data_gen():
        for images, _ in rep_ds.take(100):
            # Images are still uint8; Rescaling inside the model handles scaling
            yield [images]

    conv.representative_dataset = representative_data_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.uint8
    tfl = conv.convert()
    with open(out_path, "wb") as f:
        f.write(tfl)

if EXPORT_FP16:
    fp16_path = os.path.join(OUT_DIR, "model_fp16.tflite")
    export_tflite_fp16(model, fp16_path)
    print("Wrote FP16 TFLite model to:", fp16_path)

if EXPORT_INT8:
    rep = keras.utils.image_dataset_from_directory(
        os.path.join(DATA_ROOT, "train"),
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
    ).prefetch(AUTOTUNE)
    int8_path = os.path.join(DATA_ROOT, "model_int8.tflite")
    export_tflite_int8(model, int8_path, rep)
    print("Wrote INT8 TFLite model to:", int8_path)

print("Artifacts saved in:", OUT_DIR)