import tensorflow as tf
import numpy as np
import os

# CONFIGURAZIONE
IMG_SIZE = 96
OUTPUT_DIR = "models_out_tflite"
BASE_NAME = f"autoencoder_tiny_{IMG_SIZE}"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_autoencoder_tiny():
    input_img = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # --- ENCODER (Comprime) ---
    # 96x96 -> 48x48
    x = tf.keras.layers.Conv2D(32, (3, 3), strides=2, padding='same', activation='relu')(input_img)
    x = tf.keras.layers.BatchNormalization()(x)

    # 48x48 -> 24x24
    x = tf.keras.layers.Conv2D(64, (3, 3), strides=2, padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)

    # 24x24 -> 12x12 (Latent Space)
    x = tf.keras.layers.Conv2D(128, (3, 3), strides=2, padding='same', activation='relu')(x)
    encoded = tf.keras.layers.BatchNormalization()(x)

    # --- DECODER (Ricostruisce - Il Test Critico) ---
    # 12x12 -> 24x24
    x = tf.keras.layers.Conv2DTranspose(64, (3, 3), strides=2, padding='same', activation='relu')(encoded)
    x = tf.keras.layers.BatchNormalization()(x)

    # 24x24 -> 48x48
    x = tf.keras.layers.Conv2DTranspose(32, (3, 3), strides=2, padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)

    # 48x48 -> 96x96 (Output finale)
    # Output 3 canali (RGB), attivazione Sigmoid per avere valori [0, 1] come i pixel normalizzati
    decoded = tf.keras.layers.Conv2DTranspose(3, (3, 3), strides=2, padding='same', activation='sigmoid')(x)

    model = tf.keras.Model(input_img, decoded)
    return model

# --- ESECUZIONE ---
print(f"Costruzione Autoencoder Tiny (Input={IMG_SIZE})...")
model = build_autoencoder_tiny()
model.summary()

# Conversione TFLite INT8
print("Avvio conversione TFLite INT8...")

def representative_data_gen():
    for _ in range(100):
        # Generiamo dati [0, 1] perché l'output è Sigmoid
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
