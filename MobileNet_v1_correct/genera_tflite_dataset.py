import tensorflow as tf
import numpy as np
import os
import glob

# CONFIGURAZIONE
IMG_SIZE = 96
ALPHA = 0.25
OUTPUT_DIR = "models_out_tflite_dataset"
DATASET_DIR = "./dataset" # <--- Cartella immagini
BASE_NAME = f"mobilenet_v1_dataset_{ALPHA}_{IMG_SIZE}"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_mobilenet_keras():
    input_tensor = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model = tf.keras.applications.MobileNet(
        input_tensor=input_tensor,
        alpha=ALPHA,
        include_top=False,
        weights=None
    )
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    # Output Logits puri (No Softmax)
    outputs = tf.keras.layers.Dense(1000, activation=None)(x)
    model = tf.keras.Model(inputs=input_tensor, outputs=outputs)
    return model

# 1. Crea Modello
print("Creazione modello Keras NHWC...")
model = build_mobilenet_keras()

# 2. Converti Float32
converter = tf.lite.TFLiteConverter.from_keras_model(model)
with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_float.tflite"), 'wb') as f:
    f.write(converter.convert())

# 3. Converti Int8 (Full Integer) con Immagini Reali
def representative_data_gen():
    # Cerca file immagine
    files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        files.extend(glob.glob(os.path.join(DATASET_DIR, ext)))

    if not files:
        print(f"⚠️ Attenzione: Nessuna immagine trovata in {DATASET_DIR}, uso random fallback!")
        # Fallback se la cartella è vuota
        for _ in range(50):
             yield [np.random.rand(1, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)]
        return

    # Itera sulle immagini reali
    for file_path in files:
        # Carica e resize
        img = tf.keras.utils.load_img(file_path, target_size=(IMG_SIZE, IMG_SIZE))
        # Converti in array NHWC
        data = tf.keras.utils.img_to_array(img)
        # Normalizza [0, 255] -> [0.0, 1.0] (Cruciale per parità con PyTorch)
        data = data.astype(np.float32) / 255.0
        # Aggiungi dimensione batch: [1, 96, 96, 3]
        data = np.expand_dims(data, axis=0)
        yield [data]

converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

print(f"Conversione TFLite INT8 in corso usando immagini da {DATASET_DIR}...")
tflite_model = converter.convert()

with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite"), 'wb') as f:
    f.write(tflite_model)

print(f"✅ TFLite salvati in {OUTPUT_DIR}")
