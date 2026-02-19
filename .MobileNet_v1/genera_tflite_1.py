import tensorflow as tf
import numpy as np
import os

# CONFIGURAZIONE
IMG_SIZE = 96
ALPHA = 0.25
OUTPUT_DIR = "models_out_tflite_1"
BASE_NAME = f"mobilenet_v1_{ALPHA}_{IMG_SIZE}_correct"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_mobilenet_keras():
    input_tensor = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # Pesi Random (weights=None)
    base_model = tf.keras.applications.MobileNet(
        input_tensor=input_tensor,
        alpha=ALPHA,
        include_top=False,
        weights=None
    )

    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # --- FIX CRITICO: Niente Softmax ---
    # Usiamo solo Dense (Logits). La Softmax in INT8 su pesi random
    # causa il crash "QuantizeMultiplierGreaterThanOne" su ESP32.
    outputs = tf.keras.layers.Dense(1000)(x)

    model = tf.keras.Model(inputs=input_tensor, outputs=outputs)
    return model

# 1. Crea Modello
model = build_mobilenet_keras()

# 2. Converti TFLite INT8
def representative_data_gen():
    for _ in range(100):
        data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
        yield [data]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()

with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}.tflite"), 'wb') as f:
    f.write(tflite_model)

print(f"✅ TFLite (No Softmax) salvato in {OUTPUT_DIR}/{BASE_NAME}.tflite")
