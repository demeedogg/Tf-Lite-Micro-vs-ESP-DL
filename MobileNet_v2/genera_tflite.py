import tensorflow as tf
import numpy as np
import os

# CONFIGURAZIONE
IMG_SIZE = 96
ALPHA = 0.5
OUTPUT_DIR = "models_out_tflite"
BASE_NAME = f"mobilenet_v2_{ALPHA}_{IMG_SIZE}"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_mobilenet_v2_tflite():
    # 1. Input Esplicito (96, 96, 3)
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # 2. Carica la Backbone MobileNetV2
    # include_top=False toglie i layer finali originali (GlobalPool + Dense)
    # alpha=0.35 riduce la larghezza della rete
    base_model = tf.keras.applications.MobileNetV2(
        input_tensor=inputs,
        alpha=ALPHA,
        include_top=False,
        weights=None  # Pesi random (benchmark velocità)
    )

    x = base_model.output

    # 3. Head Personalizzata (per matchare PyTorch)
    # GlobalAveragePooling: (Batch, 7, 7, 1280) -> (Batch, 1280)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # Dense Finale (Linear, NO Softmax per benchmark puro)
    # MobileNetV2 originale ha 1280 canali in uscita con alpha=1.0,
    # ma scala con alpha. Keras gestisce questo automaticamente.
    outputs = tf.keras.layers.Dense(1000, activation=None)(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model

# --- ESECUZIONE ---
print(f"Costruzione MobileNetV2 (Alpha={ALPHA})...")
model = build_mobilenet_v2_tflite()
model.summary()

# 1. Converti in TFLite INT8
print("Avvio conversione TFLite INT8...")

def representative_data_gen():
    for _ in range(100):
        # Dati dummy NHWC [1, 96, 96, 3]
        data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
        yield [data]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
# Forza Full Integer Quantization (Input/Output int8)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()

output_path = os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite")
with open(output_path, 'wb') as f:
    f.write(tflite_model)

print(f"✅ TFLite salvato in: {output_path}")
