# export_model.py
import tensorflow as tf
from pathlib import Path

MODEL_CHECKPOINT = "../artifacts_plantlens/ckpt_fine.keras"
OUTPUT_PATH = "../artifacts_plantlens/model_fp16.tflite"

# Load Keras model
model = tf.keras.models.load_model(MODEL_CHECKPOINT)

# Convert to TFLite FP16
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
tflite_model = converter.convert()

# Save
with open(OUTPUT_PATH, 'wb') as f:
    f.write(tflite_model)

print(f"Exported to: {OUTPUT_PATH}")