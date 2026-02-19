import tensorflow as tf
import numpy as np
import os

# CONFIGURAZIONE
IMG_SIZE = 96
ALPHA = 0.25
OUTPUT_DIR = "models_out_tflite_0"
BASE_NAME = f"mobilenet_v1_{ALPHA}_{IMG_SIZE}"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_mobilenet_keras():
    # Definiamo l'input esplicito
    input_tensor = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # Usiamo l'applicazione Keras predefinita
    # include_top=False per gestire noi l'head o per evitare problemi di shape
    base_model = tf.keras.applications.MobileNet(
        input_tensor=input_tensor,
        alpha=ALPHA,
        include_top=False,
        weights=None # Pesi random per benchmark velocità (non scarichiamo ImageNet)
    )

    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    # Aggiungiamo un Dense finale (es. 10 classi per semplicità o 1000 standard)
    outputs = tf.keras.layers.Dense(1000, activation='softmax')(x)

    model = tf.keras.Model(inputs=input_tensor, outputs=outputs)
    return model

# 1. Crea Modello
print("Creazione modello Keras NHWC...")
model = build_mobilenet_keras()
# model.summary() # Decommenta se vuoi vedere i layer

# 2. Converti Float32
converter = tf.lite.TFLiteConverter.from_keras_model(model)
with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_float.tflite"), 'wb') as f:
    f.write(converter.convert())

# 3. Converti Int8 (Full Integer)
def representative_data_gen():
    for _ in range(100):
        # Dati random NHWC [1, 96, 96, 3]
        data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
        yield [data]

converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

print("Conversione TFLite INT8 in corso...")
tflite_model = converter.convert()

with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite"), 'wb') as f:
    f.write(tflite_model)

print(f"✅ TFLite salvati in {OUTPUT_DIR}")
