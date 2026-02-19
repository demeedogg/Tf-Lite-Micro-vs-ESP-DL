import tensorflow as tf
import tf2onnx
import numpy as np
import os
import shutil

# ==========================================
# 1. CONFIGURAZIONE UTENTE
# ==========================================
# Scegli il modello: 'mobilenet_v1' o 'mobilenet_v2'
MODEL_TYPE = 'mobilenet_v2'

# Parametri Modello
ALPHA = 0.35      # Larghezza rete (0.25, 0.50, 0.75, 1.0)
IMG_SIZE = 96     # Dimensione Input

# Percorsi di Output
OUTPUT_DIR = os.path.join(".", "models_out")
BASE_NAME = f"{MODEL_TYPE}_{ALPHA}_{IMG_SIZE}_backbone" # Nota: aggiunto _backbone al nome

# Creazione cartella output se non esiste
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"=== INIZIO PIPELINE: {MODEL_TYPE.upper()} BACKBONE (Alpha={ALPHA}, Input={IMG_SIZE}) ===")

# ==========================================
# 2. DEFINIZIONE MODELLO (HEADLESS / BACKBONE ONLY)
# ==========================================
def get_model(name, alpha, size):
    print(f"   Building {name} BACKBONE with input {size}x{size}...")

    # 1. Input Esplicito
    input_tensor = tf.keras.Input(shape=(size, size, 3), name='input')

    # 2. Carichiamo SOLO la base (Backbone)
    # include_top=False rimuove automaticamente Dense, GAP e Softmax.
    if name == 'mobilenet_v1':
        base_model = tf.keras.applications.MobileNet(
            input_tensor=input_tensor,
            alpha=alpha,
            include_top=False, # <--- FONDAMENTALE: Niente testa
            weights='imagenet'
        )
    elif name == 'mobilenet_v2':
        base_model = tf.keras.applications.MobileNetV2(
            input_tensor=input_tensor,
            alpha=alpha,
            include_top=False, # <--- FONDAMENTALE: Niente testa
            weights='imagenet'
        )
    else:
        raise ValueError(f"Modello {name} non supportato.")

    # 3. Output diretto della backbone
    # L'output sarà un tensore 4D. Esempio per 96x96: (Batch, 3, 3, 1280)
    # Nessun Flatten, nessun Reshape, nessun rischio di crash in ESP-DL.
    output = base_model.output

    model = tf.keras.Model(inputs=input_tensor, outputs=output)
    return model

print("-> Creazione modello Keras in memoria...")
model = get_model(MODEL_TYPE, ALPHA, IMG_SIZE)

# Stampa la shape di output per conferma
print(f"-> Output Shape del modello: {model.output_shape}")
# Dovrebbe essere (None, 3, 3, 1280) con input 96x96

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

def representative_data_gen():
    for _ in range(100):
        # Genera dati dummy random [0, 1)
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

# Conversione diretta da Keras a ONNX
model_proto, _ = tf2onnx.convert.from_keras(
    model,
    input_signature=input_signature,
    opset=13,
    output_path=path_onnx
)
print(f"   Salvato: {path_onnx}")

print("\n=== TUTTO COMPLETATO CON SUCCESSO ===")
