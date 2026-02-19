#NON VA UN CAZZO COSÌ, tflite2onnx fallisce miseramente

import tensorflow as tf
import tflite2onnx  # <--- SOSTITUITO tf2onnx CON tflite2onnx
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
IMG_SIZE = 96     # Dimensione Input (96, 128, 160, 224).
                  # Consiglio 96x96 per benchmark TinyML standard.

# Percorsi di Output
OUTPUT_DIR = os.path.join(".", "models_out")
BASE_NAME = f"{MODEL_TYPE}_{ALPHA}_{IMG_SIZE}"

# Creazione cartella output se non esiste
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"=== INIZIO PIPELINE: {MODEL_TYPE.upper()} (Alpha={ALPHA}, Input={IMG_SIZE}) ===")

# ==========================================
# 2. DEFINIZIONE E CREAZIONE MODELLO
# ==========================================
def get_model(name, alpha, size):
    print(f"   Building {name} base with input {size}x{size}...")

    # 1. Creiamo ESPLICITAMENTE il layer di input con il nome 'input'
    input_tensor = tf.keras.Input(shape=(size, size, 3), name='input')

    # 2. Carichiamo la base passando 'input_tensor'
    if name == 'mobilenet_v1':
        base_model = tf.keras.applications.MobileNet(
            input_tensor=input_tensor,
            alpha=alpha,
            include_top=False,
            weights='imagenet'
        )
    elif name == 'mobilenet_v2':
        base_model = tf.keras.applications.MobileNetV2(
            input_tensor=input_tensor,
            alpha=alpha,
            include_top=False,
            weights='imagenet'
        )
    else:
        raise ValueError(f"Modello {name} non supportato.")

    # 3. Aggiungi i layer finali
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Flatten()(x)
    output = tf.keras.layers.Dense(1000, activation='softmax')(x)

    # 4. Assembla il modello
    model = tf.keras.Model(inputs=input_tensor, outputs=output)

    return model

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

def representative_data_gen():
    for _ in range(100):
        data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3)
        yield [data.astype(np.float32)]

converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
converter_int8.representative_dataset = representative_data_gen
converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter_int8.inference_input_type = tf.int8
converter_int8.inference_output_type = tf.int8

tflite_int8 = converter_int8.convert()

path_int8 = os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite")
with open(path_int8, 'wb') as f:
    f.write(tflite_int8)
print(f"   Salvato: {path_int8}")

# ==========================================
# 5. CONVERSIONE ONNX (Via tflite2onnx)
# ==========================================
print("\n[3/3] Conversione ONNX (usando tflite2onnx)...")

# Percorso di destinazione ONNX
path_onnx = os.path.join(OUTPUT_DIR, f"{BASE_NAME}.onnx")

# tflite2onnx converte un file .tflite in .onnx.
# Usiamo il modello FLOAT32 (path_float) generato al passo 3 come sorgente.
# Questo è l'approccio standard poiché tflite2onnx lavora meglio su grafi float
# o quantizzati che devono mantenere la struttura TFLite esatta.

print(f"   Input TFLite: {path_float}")
try:
    # La funzione convert accetta i percorsi dei file
    tflite2onnx.convert(path_float, path_onnx)
    print(f"   Salvato: {path_onnx}")
except Exception as e:
    print(f"   ERRORE durante la conversione tflite2onnx: {e}")

print("\n=== TUTTO COMPLETATO CON SUCCESSO ===")
