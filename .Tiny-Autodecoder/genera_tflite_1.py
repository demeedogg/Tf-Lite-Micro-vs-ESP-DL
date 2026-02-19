import tensorflow as tf
import numpy as np
import os

IMG_SIZE = 96
OUTPUT_DIR = "models_out_tflite_1"
BASE_NAME = f"autoencoder_resize_conv_{IMG_SIZE}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_autoencoder_resize_conv():
    input_img = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # --- ENCODER (Identico a prima) ---
    x = tf.keras.layers.Conv2D(32, (3, 3), strides=2, padding='same', activation='relu')(input_img) # 48
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(64, (3, 3), strides=2, padding='same', activation='relu')(x)     # 24
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(128, (3, 3), strides=2, padding='same', activation='relu')(x)    # 12
    encoded = tf.keras.layers.BatchNormalization()(x)

    # --- DECODER (Resize + Conv) ---
    # 12 -> 24
    x = tf.keras.layers.UpSampling2D((2, 2))(encoded) # Upsample puro
    x = tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x) # Conv standard
    x = tf.keras.layers.BatchNormalization()(x)

    # 24 -> 48
    x = tf.keras.layers.UpSampling2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)

    # 48 -> 96
    x = tf.keras.layers.UpSampling2D((2, 2))(x)
    decoded = tf.keras.layers.Conv2D(3, (3, 3), padding='same', activation='sigmoid')(x)

    return tf.keras.Model(input_img, decoded)

# --- ESECUZIONE ---
print(f"Costruzione Autoencoder Resize-Conv...")
model = build_autoencoder_resize_conv()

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

with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite"), 'wb') as f:
    f.write(converter.convert())

print(f"✅ TFLite salvato in {OUTPUT_DIR}")
