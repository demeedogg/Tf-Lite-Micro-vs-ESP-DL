import tensorflow as tf
import os

# Parametri per modello "Pesante"
# Alpha 1.0 (invece di 0.25) aumenta i canali x4 -> Molti più calcoli!
# Risoluzione 224x224 (standard) o 256x256 per stressare la RAM
IMG_SIZE = 224
ALPHA = 1.0
MODEL_NAME = "mobilenet_v2_1.0_224"

print(f"Generazione {MODEL_NAME} (Keras)...")

model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    alpha=ALPHA,
    include_top=True,
    weights='imagenet'
)

# Export SavedModel (necessario per il convertitore TFLite generico)
save_path = os.path.join("..", "models_generated", f"{MODEL_NAME}_saved_model")
model.export(save_path)
print(f"SavedModel salvato in: {save_path}")

# Nota: Non facciamo la quantizzazione qui, usiamo lo script generico dopo!


#HO COMMENTATO TUTTO QUESTO PERCHÈ LO SCRIPT GENERICO PER QUANTIZZARE NON PARTE DA UN .TFLITE MA DA IL SAVED_MODEL DI KERAS, CHE VIENE SALVATO NELLE RIGHE QUA SOPRA

# 2. Conversione in TFLite (Float32)
# print("Conversione in TFLite...")
# # Convertiamo direttamente dall'oggetto model in memoria
# converter = tf.lite.TFLiteConverter.from_keras_model(model)
# tflite_model = converter.convert()
# tflite_path = os.path.join("..", f'mobilenet_v2_{ALPHA}_{IMG_SIZE}.tflite')
# with open(tflite_path, 'wb') as f:
#     f.write(tflite_model)
# print(f"-> {tflite_path} salvato.")

