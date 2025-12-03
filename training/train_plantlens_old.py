# training/train_plantlens.py
import os, json
import tensorflow as tf
from tensorflow import keras
#from tensorflow.keras import layers
layers = keras.layers

# =========================
# CONFIG (adjust as needed)
# =========================
DATA_ROOT = "../data/leafsnap_prepared"  # must contain train/val/test subfolders
OUT_DIR   = "../artifacts_mnet"

BACKBONE = "large"     # "large" or "small" (MobileNetV3 variants)
ALPHA    = 0.75        # width multiplier (0.75 good balance; try 1.0 for max accuracy)
IMG_SIZE = 224         # 224 or 256 are common for MobileNetV3
BATCH_SIZE = 32
AUTOTUNE  = tf.data.AUTOTUNE

# Training schedule
EPOCHS_HEAD = 8         # warm-up with backbone frozen
EPOCHS_FINE = 20        # fine-tune after unfreezing last ~30%
FINE_TUNE_AT_FRACTION = 0.7  # unfreeze last 30%

# Optimizers
LR_HEAD = 1e-3
LR_FINE = 5e-5
WEIGHT_DECAY = 1e-5

# Export options
EXPORT_FP16 = True
EXPORT_INT8 = False  # turn on after validating FP16

os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# DATA LOADERS
# =========================
def load_split(name: str):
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

# Save labels.txt (order must match Keras index)
with open(os.path.join(OUT_DIR, "labels.txt"), "w") as f:
    for c in class_names:
        f.write(c + "\n")

# Augmentations (mobile-friendly)
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10),
    layers.RandomBrightness(0.10),
], name="augment")

def add_pipeline(ds, training=False):
    if training:
        ds = ds.shuffle(2048).map(lambda x, y: (augment(x), y),
                                  num_parallel_calls=AUTOTUNE)
    # Scale to [0,1]; model also has a Rescaling safety layer
    ds = ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=AUTOTUNE)
    # Cache to speed up subsequent epochs
    return ds.cache().prefetch(AUTOTUNE)

train_ds = add_pipeline(train_ds, training=True)
val_ds   = add_pipeline(val_ds)
test_ds  = add_pipeline(test_ds)

# =========================
# CLASS WEIGHTS (imbalance handling)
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

print("Classes:", class_names)
print("Counts :", counts)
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
# MODEL HEAD
# =========================
inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
x = layers.Rescaling(1.0/255.0, name="rescale")(inputs)  # safety net
x = backbone(x, training=False)
x = layers.GlobalAveragePooling2D(name="gap")(x)
x = layers.Dropout(0.25, name="drop")(x)
outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
model = keras.Model(inputs, outputs)
model.summary()

# =========================
# TRAIN (head only)
# =========================
loss_head = keras.losses.SparseCategoricalCrossentropy()
opt_head  = keras.optimizers.AdamW(learning_rate=LR_HEAD, weight_decay=WEIGHT_DECAY)

model.compile(optimizer=opt_head, loss=loss_head, metrics=["accuracy"])

cb_head = [
    keras.callbacks.ModelCheckpoint(os.path.join(OUT_DIR, "ckpt_head.keras"),
                                    monitor="val_accuracy", save_best_only=True),
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
]

model.fit(train_ds,
          validation_data=val_ds,
          epochs=EPOCHS_HEAD,
          class_weight=class_weights,
          callbacks=cb_head)

# =========================
# FINE-TUNE (unfreeze tail)
# =========================
n_layers = len(backbone.layers)
freeze_until = int(n_layers * FINE_TUNE_AT_FRACTION)
for i, layer in enumerate(backbone.layers):
    layer.trainable = (i >= freeze_until)

loss_fine = keras.losses.SparseCategoricalCrossentropy()
opt_fine  = keras.optimizers.AdamW(learning_rate=LR_FINE, weight_decay=WEIGHT_DECAY)

# IMPORTANT: use SparseTopKCategoricalAccuracy for sparse labels
model.compile(
    optimizer=opt_fine,
    loss=loss_fine,
    metrics=[
        keras.metrics.SparseCategoricalAccuracy(name="acc"),
        keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3"),
    ],
)

cb_fine = [
    keras.callbacks.ModelCheckpoint(os.path.join(OUT_DIR, "ckpt_fine.keras"),
                                    monitor="val_acc", save_best_only=True),
    keras.callbacks.EarlyStopping(monitor="val_acc", patience=7, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_acc", factor=0.5, patience=3, min_lr=1e-6),
]

model.fit(train_ds,
          validation_data=val_ds,
          epochs=EPOCHS_FINE,
          class_weight=class_weights,
          callbacks=cb_fine)

# =========================
# EVALUATE
# =========================
res = model.evaluate(test_ds, verbose=0)
metrics = {"test_loss": float(res[0]), "test_acc": float(res[1])}
if len(res) > 2:
    metrics["test_top3"] = float(res[2])
with open(os.path.join(OUT_DIR, "eval.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print("Test metrics:", metrics)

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
            yield [images]  # already scaled by pipeline
    conv.representative_dataset = representative_data_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.uint8
    tfl = conv.convert()
    with open(out_path, "wb") as f:
        f.write(tfl)

# write labels.txt again (next to model) for convenience
with open(os.path.join(OUT_DIR, "labels.txt"), "w") as f:
    for c in class_names:
        f.write(c + "\n")

if EXPORT_FP16:
    fp16_path = os.path.join(OUT_DIR, "model_fp16.tflite")
    export_tflite_fp16(model, fp16_path)
    print("Wrote:", fp16_path)

if EXPORT_INT8:
    rep = keras.utils.image_dataset_from_directory(
        os.path.join(DATA_ROOT, "train"),
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
    ).map(lambda x, y: (x/255.0, y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    int8_path = os.path.join(OUT_DIR, "model_int8.tflite")
    export_tflite_int8(model, int8_path, rep)
    print("Wrote:", int8_path)

print("Artifacts in:", OUT_DIR)