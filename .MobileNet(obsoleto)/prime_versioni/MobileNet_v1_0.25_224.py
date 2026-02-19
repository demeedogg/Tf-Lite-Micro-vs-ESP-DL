import tensorflow as tf
import tf2onnx
import numpy as np
import os
import shutil

# ==========================================
# 1. CONFIGURAZIONE UTENTE
# ==========================================
# Scegli il modello: 'mobilenet_v1' o 'mobilenet_v2'
MODEL_TYPE = 'mobilenet_v1'

# Parametri Modello
ALPHA = 0.25      # Larghezza rete (0.25, 0.50, 0.75, 1.0)
IMG_SIZE = 224     # Dimensione Input (96, 128, 160, 224).
                  # Consiglio 96x96 per benchmark TinyML standard.

# Percorsi di Output
OUTPUT_DIR = os.path.join("..", "models_out")
BASE_NAME = f"{MODEL_TYPE}_{ALPHA}_{IMG_SIZE}"

# Creazione cartella output se non esiste
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"=== INIZIO PIPELINE: {MODEL_TYPE.upper()} (Alpha={ALPHA}, Input={IMG_SIZE}) ===")

# =========================================
# 2. DEFINIZIONE E CREAZIONE MODELLO (È più semplice che nella versione 96x96 perchè posso direttamente caricare anche include_top=true)
# ==========================================
def get_model(name, alpha, size):
    shape = (size, size, 3)
    if name == 'mobilenet_v1':
        # MobileNet V1: Veloce, pochi parametri, standard storico
        return tf.keras.applications.MobileNet(
            input_shape=shape, alpha=alpha, weights='imagenet', include_top=True
        )
    elif name == 'mobilenet_v2':
        # MobileNet V2: Più efficiente ma più operatori complessi (Residuals)
        return tf.keras.applications.MobileNetV2(
            input_shape=shape, alpha=alpha, weights='imagenet', include_top=True
        )
    else:
        raise ValueError(f"Modello {name} non supportato.")

print("-> Creazione modello Keras in memoria...")
model = get_model(MODEL_TYPE, ALPHA, IMG_SIZE)

# ==========================================
# 3. CONVERSIONE TFLITE FLOAT32 (Baseline)
# ==========================================
print("\n[1/3] Conversione TFLite FLOAT32...")
converter_float = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_float = converter_float.convert()

path_float = os.path.join(OUTPUT_DIR, f"{BASE_NAME}_float.tflite")
with open(path_float, 'wb') as f:
    f.write(tflite_float)
print(f"   Salvato: {path_float}")

# ==========================================
# 4. CONVERSIONE TFLITE INT8 (Quantizzazione)
# ==========================================
print("\n[2/3] Conversione TFLite INT8 (Full Integer)...")

# Generatore per la calibrazione (Representative Dataset)
def representative_data_gen():
    for _ in range(100):
        # Genera dati dummy random [0, 1)
        # Nota: Per benchmark accurati al 100% servirebbero immagini reali,
        # ma per testare la velocità/memoria del chip, i dati random bastano.
        data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3)
        yield [data.astype(np.float32)]

converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
converter_int8.representative_dataset = representative_data_gen

# FORZATURA INT8: Obbliga l'uso di operatori interi
converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter_int8.inference_input_type = tf.int8
converter_int8.inference_output_type = tf.int8

tflite_int8 = converter_int8.convert()

path_int8 = os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite")
with open(path_int8, 'wb') as f:
    f.write(tflite_int8)
print(f"   Salvato: {path_int8}")

# ==========================================
# 5. CONVERSIONE ONNX (Per ESP-DL/PPQ)
# ==========================================
print("\n[3/3] Conversione ONNX (Opset 13)...")

input_signature = [
    tf.TensorSpec([1, IMG_SIZE, IMG_SIZE, 3], tf.float32, name='input')
]

path_onnx = os.path.join(OUTPUT_DIR, f"{BASE_NAME}.onnx")

# Conversione diretta da Keras a ONNX senza passare per il disco
model_proto, _ = tf2onnx.convert.from_keras(
    model,
    input_signature=input_signature,
    opset=13,
    output_path=path_onnx
)
print(f"   Salvato: {path_onnx}")

print("\n=== TUTTO COMPLETATO CON SUCCESSO ===")
