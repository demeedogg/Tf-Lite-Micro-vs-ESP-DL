import tensorflow as tf
import numpy as np
import os

# CONFIGURAZIONE
IMG_SIZE = 96
OUTPUT_DIR = "models_out_tflite"
BASE_NAME = f"squeezenet_{IMG_SIZE}"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def fire_module(x, squeeze_planes, expand1x1_planes, expand3x3_planes):
    # Squeeze: Conv 1x1 per comprimere i canali
    x = tf.keras.layers.Conv2D(squeeze_planes, kernel_size=1, activation='relu')(x)

    # Expand: Due rami paralleli
    # Ramo 1x1
    left = tf.keras.layers.Conv2D(expand1x1_planes, kernel_size=1, activation='relu')(x)
    # Ramo 3x3 (Padding 'same' per mantenere dimensioni uguali a left)
    right = tf.keras.layers.Conv2D(expand3x3_planes, kernel_size=3, padding='same', activation='relu')(x)

    # CONCATENAZIONE: Il test critico per la memoria
    return tf.keras.layers.Concatenate(axis=-1)([left, right])

def build_squeezenet_tiny():
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # Struttura SqueezeNet v1.1
    x = tf.keras.layers.Conv2D(64, kernel_size=3, strides=2, padding='valid', activation='relu')(inputs)
    x = tf.keras.layers.MaxPooling2D(pool_size=3, strides=2)(x)

    x = fire_module(x, 16, 64, 64)
    x = fire_module(x, 16, 64, 64)
    x = tf.keras.layers.MaxPooling2D(pool_size=3, strides=2)(x)

    x = fire_module(x, 32, 128, 128)
    x = fire_module(x, 32, 128, 128)
    x = tf.keras.layers.MaxPooling2D(pool_size=3, strides=2)(x)

    x = fire_module(x, 48, 192, 192)
    x = fire_module(x, 48, 192, 192)

    # HEAD (Semplificata per 1000 classi)
    # SqueezeNet originale usa Dropout -> Conv2D -> GlobalAvgPool
    # Noi togliamo il Dropout per parità con ESP-DL e benchmark stabili

    x = tf.keras.layers.Conv2D(1000, kernel_size=1, activation=None)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    # L'output è ora (Batch, 1000)

    return tf.keras.Model(inputs, x)

# --- ESECUZIONE ---
print(f"Costruzione SqueezeNet v1.1 (Input={IMG_SIZE})...")
model = build_squeezenet_tiny()
# model.summary() # Decommenta per vedere i layer Concatenate

# Conversione TFLite INT8
print("Avvio conversione TFLite INT8...")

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

output_path = os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite")
with open(output_path, 'wb') as f:
    f.write(tflite_model)

print(f"✅ TFLite salvato in: {output_path}")
