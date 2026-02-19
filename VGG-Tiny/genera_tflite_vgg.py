import tensorflow as tf
import numpy as np
import os

IMG_SIZE = 96
OUTPUT_DIR = "models_out_tflite"
BASE_NAME = f"vgg_tiny_{IMG_SIZE}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_vgg_tiny():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        # Blocco 1
        tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2), strides=2),

        # Blocco 2
        tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2), strides=2),

        # Blocco 3
        tf.keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2), strides=2),

        # Classifier
        # Usiamo GlobalAverage al posto di Flatten per tenere i parametri bassi
        # VGG originale usa Flatten -> Dense giganti, qui ottimizziamo per Micro
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(1000, activation=None)
    ])
    return model

print("Building VGG Tiny Keras...")
model = build_vgg_tiny()
model.summary() # Noterai che è tutto "Sequential", molto pulito

# Conversione
print("Converting to TFLite INT8...")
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

print(f"✅ TFLite VGG salvato in {OUTPUT_DIR}")
