import os, json
import tensorflow as tf
from tensorflow import keras
layers = keras.layers

# ==========================================================
# CONFIG
# ==========================================================
DATA_ROOT = "../data/mendeley_prepared"   # must contain train/val/test folders
OUT_DIR   = "../artifacts_mnet_mendeley"
os.makedirs(OUT_DIR, exist_ok=True)

BACKBONE = "large"     # large | small
ALPHA    = 0.75
IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

EPOCHS_HEAD = 6
EPOCHS_FINE = 16
FINE_TUNE_AT_FRACTION = 0.7

LR_HEAD = 1e-3
LR_FINE = 5e-5
WEIGHT_DECAY = 1e-5

EXPORT_FP16 = True
EXPORT_INT8 = False  # turn on later if needed

print("\n🔥 Using TensorFlow:", tf.__version__, "\n")

# ==========================================================
# DATASET
# ==========================================================
def load_split(name):
    return keras.utils.image_dataset_from_directory(
        os.path.join(DATA_ROOT, name),
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=(name == "train")
    )

train_ds = load_split("train")
val_ds   = load_split("val")
test_ds  = load_split("test")

class_names = train_ds.class_names
num_classes = len(class_names)

labels_path = os.path.join(OUT_DIR, "labels.txt")
with open(labels_path, "w") as f:
    f.writelines([c + "\n" for c in class_names])
print("✅ Labels saved:", labels_path)

# Data pipeline
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10),
    layers.RandomBrightness(0.10),
])

def add_pipeline(ds, training=False):
    if training:
        ds = ds.shuffle(2048).map(lambda x, y: (augment(x), y), num_parallel_calls=AUTOTUNE)
    return ds.cache().prefetch(AUTOTUNE)

train_ds = add_pipeline(train_ds, True)
val_ds   = add_pipeline(val_ds)
test_ds  = add_pipeline(test_ds)

# ==========================================================
# CLASS WEIGHTS
# ==========================================================
def compute_class_counts():
    counts = []
    for cname in class_names:
        cdir = os.path.join(DATA_ROOT, "train", cname)
        counts.append(len([f for f in os.listdir(cdir) if f.endswith(".jpg")]))
    return counts

counts = compute_class_counts()
total = sum(counts)
class_weights = {i: total/(num_classes * counts[i]) for i in range(num_classes)}

print("📊 Class counts:", counts)
print("⚖ Class weights:", class_weights)

# ==========================================================
# MODEL
# ==========================================================
if BACKBONE == "large":
    backbone = keras.applications.MobileNetV3Large(
        include_top=False, alpha=ALPHA,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling=None, weights="imagenet"
    )
else:
    backbone = keras.applications.MobileNetV3Small(
        include_top=False, alpha=ALPHA,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling=None, weights="imagenet"
    )

inputs  = keras.Input((IMG_SIZE, IMG_SIZE, 3))
x = layers.Rescaling(1/255.0)(inputs)
x = backbone(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.summary()

loss_fn = keras.losses.SparseCategoricalCrossentropy()

# ==========================================================
# OPTIMIZERS (NO AdamW – fastest for M-series chips)
# ==========================================================
opt_head = keras.optimizers.Adam(LR_HEAD)
opt_fine = keras.optimizers.Adam(LR_FINE)

# ==========================================================
# PHASE 1 - HEAD ONLY
# ==========================================================
for layer in backbone.layers:
    layer.trainable = False

model.compile(optimizer=opt_head, loss=loss_fn, metrics=["accuracy"])

history_head = model.fit(
    train_ds, validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    class_weight=class_weights
)

# ==========================================================
# PHASE 2 - UNFREEZE TAIL
# ==========================================================
n = len(backbone.layers)
freeze_until = int(n * FINE_TUNE_AT_FRACTION)

for i, layer in enumerate(backbone.layers):
    layer.trainable = (i >= freeze_until)

model.compile(optimizer=opt_fine, loss=loss_fn, metrics=["accuracy"])

history_fine = model.fit(
    train_ds, validation_data=val_ds,
    epochs=EPOCHS_FINE,
    class_weight=class_weights
)

# ==========================================================
# MERGE HISTORY
# ==========================================================
full_hist = {}
for k, v in history_head.history.items(): full_hist[k] = v[:]
for k, v in history_fine.history.items():
    full_hist[k] = full_hist.get(k, []) + v

with open(os.path.join(OUT_DIR, "history.json"), "w") as f:
    json.dump(full_hist, f, indent=2)

print("📁 Saved training history")

# ==========================================================
# TEST SET EVALUATION
# ==========================================================
results = model.evaluate(test_ds, verbose=0)
print("\n🎯 TEST RESULTS:", results)

with open(os.path.join(OUT_DIR,"eval.json"),"w") as f:
    json.dump({"loss":float(results[0]), "acc":float(results[1])}, f, indent=2)

# ==========================================================
# EXPORT TFLITE FP16
# ==========================================================
if EXPORT_FP16:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations=[tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_types=[tf.float16]
    tfl = conv.convert()
    path = os.path.join(OUT_DIR,"model_fp16.tflite")
    open(path,"wb").write(tfl)
    print("💾 Saved FP16:", path)

print("\n✅ All artifacts inside:", OUT_DIR)