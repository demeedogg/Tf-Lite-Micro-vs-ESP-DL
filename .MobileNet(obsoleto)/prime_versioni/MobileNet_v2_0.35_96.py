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
IMG_SIZE = 96     # Dimensione Input (96, 128, 160, 224).
                  # Consiglio 96x96 per benchmark TinyML standard.

# Percorsi di Output
OUTPUT_DIR = os.path.join(".", "models_out")
BASE_NAME = f"{MODEL_TYPE}_{ALPHA}_{IMG_SIZE}"

# Creazione cartella output se non esiste
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"=== INIZIO PIPELINE: {MODEL_TYPE.upper()} (Alpha={ALPHA}, Input={IMG_SIZE}) ===")


##########################################
#    tentativi di aggiustare get_mdoel()
##########################################

####### 1 #########
# commento perché provo con un metodo diverso, in cui non provo ad inserire a parte il layer denso finale ma ci metto un layer di convoluzione che fa la stessa cosa
# ==========================================
# 2. DEFINIZIONE E CREAZIONE MODELLO (serve togliere lo strato finale denso per poter aver input 96x96, che è lo standard per tinyML)
# ==========================================
# def get_model(name, alpha, size):
#     print(f"   Building {name} base with input {size}x{size}...")
#
#     # 1. Creiamo ESPLICITAMENTE il layer di input con il nome 'input'
#     # Questo garantisce che tf2onnx trovi esattamente ciò che cerca nella signature.
#     input_tensor = tf.keras.Input(shape=(size, size, 3), name='input')
#
#     # 2. Carichiamo la base passando 'input_tensor' invece di 'input_shape'
#     if name == 'mobilenet_v1':
#         base_model = tf.keras.applications.MobileNet(
#             input_tensor=input_tensor, # <--- USIAMO QUESTO
#             alpha=alpha,
#             include_top=False,
#             weights='imagenet'
#         )
#     elif name == 'mobilenet_v2':
#         base_model = tf.keras.applications.MobileNetV2(
#             input_tensor=input_tensor, # <--- USIAMO QUESTO
#             alpha=alpha,
#             include_top=False,
#             weights='imagenet'
#         )
#     else:
#         raise ValueError(f"Modello {name} non supportato.")
#
#     # 3. Aggiungi i layer finali
#     x = base_model.output
#     x = tf.keras.layers.GlobalAveragePooling2D()(x)
#     x = tf.keras.layers.Flatten()(x)
#     output = tf.keras.layers.Dense(1000, activation='softmax')(x)
#
#     # 4. Assembla il modello usando il TENSOR di input esplicito
#     model = tf.keras.Model(inputs=input_tensor, outputs=output)
#
#     return model
#


##########  2  ##############
# 2 tentativo con layer di convoluzione e non layer denso finale
# def get_model(name, alpha, size):
#     print(f"   Building {name} base with input {size}x{size}...")
#
#     # 1. Input Esplicito
#     input_tensor = tf.keras.Input(shape=(size, size, 3), name='input')
#
#     # 2. Base MobileNet
#     if name == 'mobilenet_v1':
#         base_model = tf.keras.applications.MobileNet(
#             input_tensor=input_tensor, alpha=alpha, include_top=False, weights='imagenet'
#         )
#     elif name == 'mobilenet_v2':
#         base_model = tf.keras.applications.MobileNetV2(
#             input_tensor=input_tensor, alpha=alpha, include_top=False, weights='imagenet'
#         )
#
#     x = base_model.output
#
#     # 3. TRUCCO PER ESP-DL: Evitiamo Flatten e Dense
#     # Usiamo GlobalAveragePooling2D che riduce a (Batch, 1, 1, Channels)
#     x = tf.keras.layers.GlobalAveragePooling2D()(x)
#
#     # Reshape forzato a (1, 1, Canali) per essere sicuri che la Conv2D lo accetti
#     # Nota: alpha 0.35 su V2 esce con 1280 canali solitamente
#     channels = x.shape[-1]
#     x = tf.keras.layers.Reshape((1, 1, channels))(x)
#
#     # 4. Sostituiamo DENSE con CONV2D 1x1
#     # 1000 classi, kernel 1x1. È matematicamente un Dense Layer ma ESP-DL non lo scarta.
#     output = tf.keras.layers.Conv2D(1000, (1, 1), activation='softmax', name='output_conv')(x)
#
#     # Se serve l'output piatto alla fine per compatibilità, aggiungiamo Flatten ORA
#     # Ma per ESP-DL spesso va bene anche l'output 1x1x1000
#     output = tf.keras.layers.Flatten()(output)
#
#     model = tf.keras.Model(inputs=input_tensor, outputs=output)
#     return model



####### 3 ########
# #soluzione trovata da gemini in una nuova chat, terzo tentativo, non ha comunque funzionato
# def get_model(name, alpha, size):
#     print(f"   Building {name} base with input {size}x{size}...")
#
#     input_tensor = tf.keras.Input(shape=(size, size, 3), name='input')
#
#     if name == 'mobilenet_v1':
#         base_model = tf.keras.applications.MobileNet(
#             input_tensor=input_tensor,
#             alpha=alpha,
#             include_top=False,
#             weights='imagenet'
#         )
#     elif name == 'mobilenet_v2':
#         base_model = tf.keras.applications.MobileNetV2(
#             input_tensor=input_tensor,
#             alpha=alpha,
#             include_top=False,
#             weights='imagenet'
#         )
#     else:
#         raise ValueError(f"Modello {name} non supportato.")
#
#     x = base_model.output
#
#     # 1. Manteniamo le dimensioni spaziali 1x1 invece di appiattire
#     # GlobalAveragePooling2D riduce HxW a 1x1 se l'input è corretto,
#     # ma per sicurezza usiamo GlobalAveragePooling2D con keepdims=True se disponibile
#     # oppure ci affidiamo al fatto che output è (Batch, 1, 1, C) dopo il pool standard se non flattiamo.
#
#     # Keras GAP standard produce (Batch, C). Per ESP-DL vogliamo (Batch, 1, 1, C).
#     # Trucco: Usiamo un Reshape esplicito DOPO il GAP o usiamo un Conv2D direttamente se l'output è già ridotto.
#
#     x = tf.keras.layers.GlobalAveragePooling2D()(x) # Output: (Batch, 1280)
#     x = tf.keras.layers.Reshape((1, 1, x.shape[-1]))(x) # Output: (Batch, 1, 1, 1280) RIPRISTINA 4D
#
#     # 2. Sostituiamo Dense con Conv2D 1x1
#     # Dense(1000) diventa Conv2D(1000, kernel_size=1)
#     # RIMUOVIAMO l'activation='softmax'. La faremo (se serve) lato C++, ma per benchmark è inutile.
#     output = tf.keras.layers.Conv2D(1000, kernel_size=1, activation=None, name='output_conv')(x)
#
#     # Output finale: (Batch, 1, 1, 1000) -> Molto più digeribile per ESP-DL
#
#     model = tf.keras.Model(inputs=input_tensor, outputs=output)
#
#     return model


###### 4 ######

def get_model(name, alpha, size):
    print(f"   Building {name} base with input {size}x{size}...")

    input_tensor = tf.keras.Input(shape=(size, size, 3), name='input')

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

    x = base_model.output

    # --- LA SOLUZIONE ---
    # keepdims=True mantiene l'output come (Batch, 1, 1, Channels).
    # Non serve più Reshape. Il tensore resta 4D compatibile con Conv2D.
    x = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(x)

    # Conv2D 1x1 sostituisce la Dense.
    # Activation=None perché la Softmax per il benchmark è inutile (e numericamente pesante)
    output = tf.keras.layers.Conv2D(1000, kernel_size=1, activation=None, name='output_conv')(x)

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
