import os
# FORZIAMO LA MODALITÀ LEGACY per evitare l'errore che hai avuto prima con Keras
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import tensorflow as tf
import numpy as np

print("Caricamento modello Keras...")
model = tf.keras.models.load_model('visual_wake_words.h5')

# --- CONFIGURAZIONE DATASET RAPPRESENTATIVO ---
# Questo serve a "calibrare" i pesi da float a int8.
# Per un benchmark di VELOCITÀ, i dati random vanno bene.
# (Per un benchmark di ACCURACY, qui servirebbero foto reali).
def representative_dataset():
    for _ in range(100):
        # Generiamo dati random con la forma (1, 96, 96, 3) e valori tra -1 e 1
        # MobileNet V1 solitamente usa input normalizzati tra -1 e 1
        data = np.random.rand(1, 96, 96, 3) * 2 - 1
        yield [data.astype(np.float32)]

# --- CONFIGURAZIONE CONVERTITORE ---
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset

# IMPOSIZIONI PER ESP32 (TFLite Micro)
# 1. Assicura che tutti i calcoli interni siano interi
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
# 2. Forza l'input del modello ad essere int8 (non float!)
converter.inference_input_type = tf.int8
# 3. Forza l'output del modello ad essere int8
converter.inference_output_type = tf.int8

print("Inizio conversione e quantizzazione...")
try:
    tflite_model_quant = converter.convert()

    # Salvataggio
    output_filename = 'vww_int8.tflite'
    with open(output_filename, 'wb') as f:
        f.write(tflite_model_quant)

    print(f"\nSUCCESS! Generato: {output_filename}")
    print(f"Dimensioni: {len(tflite_model_quant) / 1024:.2f} KB")

except Exception as e:
    print(f"\nERRORE: {e}")
