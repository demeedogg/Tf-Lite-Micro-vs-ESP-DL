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
IMG_SIZE = 96     # Dimensione Input (96, 128, 160, 224).
                  # Consiglio 96x96 per benchmark TinyML standard.

# Percorsi di Output
OUTPUT_DIR = os.path.join(".", "models_out")
BASE_NAME = f"{MODEL_TYPE}_{ALPHA}_{IMG_SIZE}"

# Creazione cartella output se non esiste
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"=== INIZIO PIPELINE: {MODEL_TYPE.upper()} (Alpha={ALPHA}, Input={IMG_SIZE}) ===")

# ==========================================
# 2. DEFINIZIONE E CREAZIONE MODELLO (serve togliere lo strato finale denso per poter aver input 96x96, che è lo standard per tinyML)
# ==========================================
def get_model(name, alpha, size):
    print(f"   Building {name} base with input {size}x{size}...")

    # 1. Creiamo ESPLICITAMENTE il layer di input con il nome 'input'
    # Questo garantisce che tf2onnx trovi esattamente ciò che cerca nella signature.
    input_tensor = tf.keras.Input(shape=(size, size, 3), name='input')

    # 2. Carichiamo la base passando 'input_tensor' invece di 'input_shape'
    if name == 'mobilenet_v1':
        base_model = tf.keras.applications.MobileNet(
            input_tensor=input_tensor, # <--- USIAMO QUESTO
            alpha=alpha,
            include_top=False,
            weights='imagenet'
        )
    elif name == 'mobilenet_v2':
        base_model = tf.keras.applications.MobileNetV2(
            input_tensor=input_tensor, # <--- USIAMO QUESTO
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

    output = tf.keras.layers.Dense(1000, activation='softmax')(x) #commento perchè provo con la modalità sotto per velocizzare un pelo di più

    # MODIFICA: Separa Dense e Softmax
    # Spesso i quantizzatori gestiscono meglio Dense puro (Linear) in INT8
    # e lasciano Softmax a parte.
    # x = tf.keras.layers.Dense(1000)(x)

    # 4. Assembla il modello usando il TENSOR di input esplicito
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
