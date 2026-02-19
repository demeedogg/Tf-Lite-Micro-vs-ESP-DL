import tensorflow as tf
import tf2onnx
import numpy as np
import os
import shutil

# ==========================================
# 1. CONFIGURAZIONE
# ==========================================
IMG_SIZE = 96
BATCH_SIZE = 1
OUTPUT_DIR = os.path.join(".", "models_out")
BASE_NAME = f"simple_cnn_96"

# Pulisce e ricrea la cartella output
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"=== GENERAZIONE MODELLO: {BASE_NAME} ===")

# ==========================================
# 2. DEFINIZIONE MODELLO (Simple CNN)
# ==========================================
def create_model():
    # Keras usa sempre NHWC. Non lo cambiamo qui.
    input_tensor = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name='input')

    x = input_tensor

    # Blocco 1
    x = tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    # Blocco 2
    x = tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    # Blocco 3
    x = tf.keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    # Testa "Headless-like" per evitare Flatten/Reshape
    # Output sarà (Batch, 1, 1, 128)
    x = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(x)

    # Classificatore (10 classi) tramite Conv2D 1x1
    # Niente Softmax per il benchmark (risparmiamo cicli CPU)
    output = tf.keras.layers.Conv2D(10, (1, 1), activation=None, name='output_node')(x)

    model = tf.keras.Model(inputs=input_tensor, outputs=output)
    return model

model = create_model()
model.summary()

# ==========================================
# 3. TFLITE (FLOAT & INT8)
# ==========================================
print("\n[1/3] Generazione TFLite...")

# -- Float32 --
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_float = converter.convert()
with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_float.tflite"), 'wb') as f:
    f.write(tflite_float)
print("   -> Float32 salvato")

# -- Int8 --
def representative_data_gen():
    for _ in range(100):
        # Dati random per calibrazione
        data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3)
        yield [data.astype(np.float32)]

converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_int8 = converter.convert()
with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite"), 'wb') as f:
    f.write(tflite_int8)
print("   -> Int8 salvato")

# ==========================================
# 4. ONNX (CON WRAPPER FIX)
# ==========================================
print("\n[2/3] Generazione ONNX (Clean Graph)...")

# --- IL FIX ---
# Creiamo una funzione wrapper che accetta NCHW (quello che ONNX vuole)
# e lo converte in NHWC (quello che Keras vuole) internamente.
# tf2onnx fonderà questa trasposizione con quella interna di Keras,
# eliminando i nodi "Transpose" inutili che facevano crashare ESP32.

@tf.function
def onnx_export_wrapper(input_nchw):
    # 1. Input esterno: (1, 3, 96, 96) -> NCHW
    # 2. Trasposizione manuale a NHWC per il modello
    input_nhwc = tf.transpose(input_nchw, perm=[0, 2, 3, 1])
    # 3. Il modello Keras esegue
    return model(input_nhwc)

# Definiamo la signature dell'input per ONNX (NCHW)
spec = (tf.TensorSpec((1, 3, IMG_SIZE, IMG_SIZE), tf.float32, name="input"),)

path_onnx = os.path.join(OUTPUT_DIR, f"{BASE_NAME}.onnx")

# CORREZIONE ERRORE PRECEDENTE: Passiamo 'onnx_export_wrapper' direttamente
tf2onnx.convert.from_function(
    function=onnx_export_wrapper,
    input_signature=spec,
    opset=13,
    output_path=path_onnx
)

print(f"   -> ONNX salvato: {path_onnx}")
print("\n=== TUTTO COMPLETATO ===")
