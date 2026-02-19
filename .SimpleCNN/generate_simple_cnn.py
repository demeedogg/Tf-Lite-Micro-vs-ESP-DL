import tensorflow as tf
import tf2onnx
import numpy as np
import os

# ==========================================
# 1. CONFIGURAZIONE
# ==========================================
IMG_SIZE = 96
BATCH_SIZE = 1
OUTPUT_DIR = os.path.join(".", "models_out")
BASE_NAME = f"simple_cnn_96"

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"=== GENERAZIONE MODELLO: {BASE_NAME} ===")

# ==========================================
# 2. DEFINIZIONE MODELLO (ARCHITETTURA SICURA)
# ==========================================
def create_safe_cnn():
    # Definiamo l'input come NHWC per Keras (Standard)
    input_tensor = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name='input')

    x = input_tensor

    # --- BLOCCO 1 ---
    # Conv standard: pesante, ottima per testare l'acceleratore hardware
    x = tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x) # Output: 48x48

    # --- BLOCCO 2 ---
    x = tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x) # Output: 24x24

    # --- BLOCCO 3 ---
    x = tf.keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x) # Output: 12x12

    # --- BLOCCO 4 ---
    # Convoluzione più profonda
    x = tf.keras.layers.Conv2D(256, (3, 3), padding='same', activation='relu')(x)

    # --- TESTA (HEAD) ---
    # Usiamo il trucco keepdims=True per evitare Flatten/Reshape
    # Riduce da 12x12 a 1x1
    x = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(x)

    # Classificatore finale (es. 10 classi) fatto con Conv2D 1x1
    # Niente Softmax per evitare calcoli inutili nel benchmark
    output = tf.keras.layers.Conv2D(10, (1, 1), activation=None, name='output_node')(x)

    model = tf.keras.Model(inputs=input_tensor, outputs=output)
    return model

model = create_safe_cnn()
print(f"-> Model Output Shape: {model.output_shape}")
# Deve essere (None, 1, 1, 10). Se è così, ESP-DL non crasherà.

# ==========================================
# 3. TFLITE FLOAT32
# ==========================================
print("\n[1/3] TFLite Float32...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_float = converter.convert()
with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_float.tflite"), 'wb') as f:
    f.write(tflite_float)

# ==========================================
# 4. TFLITE INT8 (Representative Dataset)
# ==========================================
print("\n[2/3] TFLite INT8...")
def representative_data_gen():
    for _ in range(100):
        data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3)
        yield [data.astype(np.float32)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
tflite_int8 = converter.convert()

with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite"), 'wb') as f:
    f.write(tflite_int8)

# ==========================================
# 5. ONNX (Per ESP-DL) - FIX LAYOUT APPLICATO
# ==========================================
print("\n[3/3] ONNX")

# Diciamo a ONNX che l'input finale sarà NCHW (1, 3, 96, 96), invece no porca madonna deve essere channel last
spec = (tf.TensorSpec((1, IMG_SIZE, IMG_SIZE,3), tf.float32, name="input"),)

model_proto, _ = tf2onnx.convert.from_keras(
    model,
    input_signature=spec,
    opset=13,
    output_path=os.path.join(OUTPUT_DIR, f"{BASE_NAME}.onnx"),
    inputs_as_nchw=['input'] # <--- IL FIX CHE EVITA I TRANSPOSE
)

print("\n=== FATTO ===")
print(f"File salvati in: {OUTPUT_DIR}")
