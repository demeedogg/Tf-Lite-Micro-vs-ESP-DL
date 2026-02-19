import tensorflow as tf
import numpy as np
import os

# CONFIGURAZIONE
IMG_SIZE = 96
OUTPUT_DIR = "models_out"
BASE_NAME = "resnet_tiny"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def resnet_block(x, filters, kernel_size=3, stride=1):
    shortcut = x

    # Se cambiamo dimensioni (stride > 1) o filtri, adattiamo la shortcut
    if stride != 1 or x.shape[-1] != filters:
        shortcut = tf.keras.layers.Conv2D(filters, 1, strides=stride, padding='valid', use_bias=False)(shortcut)
        shortcut = tf.keras.layers.BatchNormalization()(shortcut)

    # Primo strato del blocco
    x = tf.keras.layers.Conv2D(filters, kernel_size, strides=stride, padding='same', use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)

    # Secondo strato del blocco
    x = tf.keras.layers.Conv2D(filters, kernel_size, strides=1, padding='same', use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)

    # Addizione (Skip Connection)
    x = tf.keras.layers.Add()([x, shortcut])
    x = tf.keras.layers.Activation('relu')(x)
    return x

#================================================================================================#
#QUA VIENE DEFINITA ANCHE LA SOFTMAX , NELLO SCRIPT DI ESPDL NON VIENE USATA , QUINDI DIREI

# def build_resnet_tiny():
#     inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
#
#     # STEM: 96x96 -> 48x48
#     x = tf.keras.layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False)(inputs)
#     x = tf.keras.layers.BatchNormalization()(x)
#     x = tf.keras.layers.Activation('relu')(x)
#
#     # BLOCK 1: 48x48 -> 48x48
#     x = resnet_block(x, 32, stride=1)
#
#     # BLOCK 2: 48x48 -> 24x24
#     x = resnet_block(x, 64, stride=2)
#
#     # HEAD
#     x = tf.keras.layers.GlobalAveragePooling2D()(x)
#     outputs = tf.keras.layers.Dense(10, activation='softmax')(x)
#
#     return tf.keras.Model(inputs, outputs)

#QUA NON VIENE DEFINITA LA SOFTMAX, PIÙ FAIR RISPETTO A genera_espdl
def build_resnet_tiny():
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # STEM: 96x96 -> 48x48
    x = tf.keras.layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)

    # BLOCK 1: 48x48 -> 48x48
    x = resnet_block(x, 32, stride=1)

    # BLOCK 2: 48x48 -> 24x24
    x = resnet_block(x, 64, stride=2)

    # HEAD
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # MODIFICA: Rimosso activation='softmax'.
    # Ora il layer è lineare e restituisce i "logits" grezzi, esattamente come PyTorch.
    outputs = tf.keras.layers.Dense(10)(x)

    return tf.keras.Model(inputs, outputs)
#=================================================================================================#

# 1. Crea Modello
model = build_resnet_tiny()
model.summary()

# 2. Converti Float32
converter = tf.lite.TFLiteConverter.from_keras_model(model)
with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_float.tflite"), 'wb') as f:
    f.write(converter.convert())

# 3. Converti Int8
def representative_data_gen():
    for _ in range(100):
        data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
        yield [data]

converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite"), 'wb') as f:
    f.write(converter.convert())

print(f"✅ TFLite salvati in {OUTPUT_DIR}")
