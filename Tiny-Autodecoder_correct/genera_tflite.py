import tensorflow as tf
import numpy as np
import os

IMG_SIZE = 96
OUTPUT_DIR = "models_out_tflite"
BASE_NAME = f"autoencoder_tiny_correct{IMG_SIZE}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_autoencoder_resize_conv():
    input_img = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # --- ENCODER ---
    # Layer 1: 96 -> 48
    # Rimossa activation='relu' interna, aggiunta Activation esplicita dopo BN
    x = tf.keras.layers.Conv2D(32, (3, 3), strides=2, padding='same', activation=None)(input_img)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)

    # Layer 2: 48 -> 24
    x = tf.keras.layers.Conv2D(64, (3, 3), strides=2, padding='same', activation=None)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)

    # Layer 3: 24 -> 12
    x = tf.keras.layers.Conv2D(128, (3, 3), strides=2, padding='same', activation=None)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    encoded = tf.keras.layers.Activation('relu')(x)

    # --- DECODER (Resize + Conv) ---
    # 12 -> 24
    x = tf.keras.layers.UpSampling2D((2, 2))(encoded) # Upsample puro
    x = tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation=None)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)

    # 24 -> 48
    x = tf.keras.layers.UpSampling2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation=None)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)

    # 48 -> 96
    # L'ultimo layer usa Sigmoid, non ha BN successiva, quindi l'ordine è ininfluente
    # ma lo lasciamo standard come da originale.
    x = tf.keras.layers.UpSampling2D((2, 2))(x)
    decoded = tf.keras.layers.Conv2D(3, (3, 3), padding='same', activation='sigmoid')(x)

    return tf.keras.Model(input_img, decoded)

# --- ESECUZIONE ---
print(f"Costruzione Autoencoder Resize-Conv (Fixed Order: Conv->BN->ReLU)...")
model = build_autoencoder_resize_conv()

# Visualizziamo il summary per confermare i layer separati
model.summary()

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
