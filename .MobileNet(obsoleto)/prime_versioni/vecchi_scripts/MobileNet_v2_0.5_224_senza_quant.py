import tensorflow as tf
import tf2onnx
import os
import shutil

# --- CONFIGURAZIONE ---

IMG_SIZE = 224

ALPHA = 0.5

SAVED_MODEL_DIR = os.path.join(".", "MobileNet_v2_0.5_224/mobilenet_v2_saved_model")

ONNX_PATH = os.path.join(".", f"mobilenet_v2_{ALPHA}_{IMG_SIZE}.onnx")

TFLITE_PATH = os.path.join(".", f'mobilenet_v2_{ALPHA}_{IMG_SIZE}.tflite')



print(f"--- Generazione MobileNetV2 (Alpha={ALPHA}, Input={IMG_SIZE}x{IMG_SIZE}) ---")

# 1. Creazione Modello Keras
model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    alpha=ALPHA,
    include_top=True,
    weights='imagenet'
)

# 2. Salvataggio in formato SavedModel (Standard TF)
# Puliamo la cartella se esiste per evitare errori di sovrascrittura
if os.path.exists(SAVED_MODEL_DIR):
    shutil.rmtree(SAVED_MODEL_DIR)

print(f"Salvataggio SavedModel in: {SAVED_MODEL_DIR}...")
# Usa tf.saved_model.save invece di model.export per massima compatibilità con tf2onnx
tf.saved_model.save(model, SAVED_MODEL_DIR)

# 3. Conversione in TFLite (Float32)
print("Conversione in TFLite...")
converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)
tflite_model = converter.convert()

with open(TFLITE_PATH, 'wb') as f:
    f.write(tflite_model)
print(f"-> TFLite salvato: {TFLITE_PATH}")



# 4. Conversione in ONNX (via tf2onnx)
print("Conversione in ONNX...")

# Specifica l'opset (13 è lo standard aureo per ESP32)
input_signature = [
    tf.TensorSpec([1, IMG_SIZE, IMG_SIZE, 3], tf.float32, name='input_1')
]

# CORREZIONE: Usiamo .from_keras direttamente sull'oggetto 'model' in memoria
# Questo funziona perché sei su TF 2.15 (compatibile)
model_proto, external_tensor_storage = tf2onnx.convert.from_keras(
    model,
    input_signature=input_signature,
    opset=13,
    output_path=ONNX_PATH
)

print(f"-> ONNX salvato: {ONNX_PATH}")
