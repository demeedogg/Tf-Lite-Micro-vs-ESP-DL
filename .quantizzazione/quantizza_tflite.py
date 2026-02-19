import tensorflow as tf
import numpy as np
import os

# Configurazione percorsi
IMG_SIZE = 224
saved_model_dir = os.path.join("..", "mobilenet_v1_saved_model")
output_path = os.path.join("..", "mobilenet_v1_0.25_224_quant_int8.tflite")

print(f"Caricamento modello da: {saved_model_dir}")

# 1. Generatore del Representative Dataset
# Questo simula il processo di calibrazione che farai anche in ESP-PPQ.
# Generiamo 100 campioni casuali per definire i range min/max dei tensori.
def representative_data_gen():
    for _ in range(100):
        # Genera dati fake normalizzati come il modello si aspetta (spesso tra -1 e 1 o 0 e 1)
        # MobileNetV1 di solito lavora bene con input normalizzati.
        data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3)
        yield [data.astype(np.float32)]

# 2. Configurazione Converter
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

# Abilita ottimizzazioni
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Imposta il dataset per la calibrazione
converter.representative_dataset = representative_data_gen

# 3. Forzatura Full Integer (Int8)
# Questo assicura che NON ci siano operazioni float nel grafo (eccetto input/output se non specificato)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

# 4. Configurazione Input/Output
# Fondamentale per MCU: vogliamo che l'interfaccia del modello sia int8,
# così l'ESP32 non deve fare conversione float->int a runtime.
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

print("Inizio quantizzazione Int8...")
tflite_quant_model = converter.convert()

# 5. Salvataggio
with open(output_path, 'wb') as f:
    f.write(tflite_quant_model)

print(f"Fatto! Modello quantizzato salvato in: {output_path}")
print(f"Dimensione file: {len(tflite_quant_model) / 1024:.2f} KB")
