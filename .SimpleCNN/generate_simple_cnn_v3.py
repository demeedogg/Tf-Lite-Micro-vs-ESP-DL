import tensorflow as tf
import numpy as np
import os
import shutil
import onnx
from onnx import helper, TensorProto

# ==========================================
# 1. CONFIGURAZIONE
# ==========================================
IMG_SIZE = 96
OUTPUT_DIR = os.path.join(".", "models_out")
BASE_NAME = "simple_cnn_96"

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"=== GENERAZIONE BENCHMARK SUITE: {BASE_NAME} ===")

# ==============================================================================
# PARTE A: TFLITE (Usiamo Keras perché è nativo e funziona bene per TFLite)
# ==============================================================================
print("\n[A] Generazione TFLite (Keras Wrapper)...")

def create_keras_model():
    input_tensor = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name='input')
    x = input_tensor
    # Blocco 1
    x = tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    # Blocco 2
    x = tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    # Blocco 3
    x = tf.keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    # Testa
    x = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(x)
    output = tf.keras.layers.Conv2D(10, (1, 1), activation=None, name='output_node')(x)
    return tf.keras.Model(inputs=input_tensor, outputs=output)

keras_model = create_keras_model()

# 1. TFLite Float
converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_float.tflite"), 'wb') as f:
    f.write(converter.convert())

# 2. TFLite Int8
def representative_data_gen():
    for _ in range(50):
        data = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3)
        yield [data.astype(np.float32)]

converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
with open(os.path.join(OUTPUT_DIR, f"{BASE_NAME}_int8.tflite"), 'wb') as f:
    f.write(converter.convert())

print("   -> TFLite models generated.")

# ==============================================================================
# PARTE B: ONNX MANUALE (Costruzione Chirurgica per ESP-DL)
# ==============================================================================
print("\n[B] Generazione ONNX (Manual Construction - NCHW Pure)...")

# Helper per creare pesi random (C_OUT, C_IN, K, K)
def make_weight(name, shape):
    # Xavier init (approssimato)
    w = np.random.randn(*shape).astype(np.float32) / np.sqrt(shape[1])
    return onnx.helper.make_tensor(name, TensorProto.FLOAT, shape, w.flatten().tolist())

def make_bias(name, shape):
    b = np.zeros(shape).astype(np.float32)
    return onnx.helper.make_tensor(name, TensorProto.FLOAT, shape, b.flatten().tolist())

# --- COSTRUZIONE GRAFO ONNX ---
# Struttura identica a sopra:
# Input(1,3,96,96) -> Conv32 -> Relu -> MaxPool -> Conv64 -> Relu -> MaxPool -> Conv128 -> Relu -> MaxPool -> GAP -> Conv10

inputs = [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 96, 96])]
outputs = [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 1, 1])]

nodes = []
initializers = []

# --- Blocco 1 ---
# Conv 3->32
initializers.append(make_weight('W1', [32, 3, 3, 3]))
initializers.append(make_bias('B1', [32]))
nodes.append(helper.make_node('Conv', ['input', 'W1', 'B1'], ['conv1'], kernel_shape=[3, 3], pads=[1, 1, 1, 1])) # Same padding
nodes.append(helper.make_node('Relu', ['conv1'], ['relu1']))
# MaxPool
nodes.append(helper.make_node('MaxPool', ['relu1'], ['pool1'], kernel_shape=[2, 2], strides=[2, 2]))

# --- Blocco 2 ---
# Conv 32->64
initializers.append(make_weight('W2', [64, 32, 3, 3]))
initializers.append(make_bias('B2', [64]))
nodes.append(helper.make_node('Conv', ['pool1', 'W2', 'B2'], ['conv2'], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
nodes.append(helper.make_node('Relu', ['conv2'], ['relu2']))
# MaxPool
nodes.append(helper.make_node('MaxPool', ['relu2'], ['pool2'], kernel_shape=[2, 2], strides=[2, 2]))

# --- Blocco 3 ---
# Conv 64->128
initializers.append(make_weight('W3', [128, 64, 3, 3]))
initializers.append(make_bias('B3', [128]))
nodes.append(helper.make_node('Conv', ['pool2', 'W3', 'B3'], ['conv3'], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
nodes.append(helper.make_node('Relu', ['conv3'], ['relu3']))
# MaxPool
nodes.append(helper.make_node('MaxPool', ['relu3'], ['pool3'], kernel_shape=[2, 2], strides=[2, 2]))

# --- Testa Modificata ---
# 1. GlobalAveragePool
nodes.append(helper.make_node('GlobalAveragePool', ['pool3'], ['gap_out']))

# 2. Flatten (Necessario per collegare il GAP al Gemm/Dense)
nodes.append(helper.make_node('Flatten', ['gap_out'], ['flatten_out'], axis=1))

# 3. Classificatore GEMM (Dense) invece di Conv 1x1
# In ONNX Gemm calcola: Y = alpha * A * B + beta * C
# A = Input [1, 128]
# B = Pesi. Per Gemm standard si usa spesso [Out, In] con transB=1.
# Conv precedente era [10, 128, 1, 1]. Qui usiamo [10, 128].

# Creazione pesi per Gemm (10 output, 128 input)
# Nota: La shape è [10, 128] perché useremo transB=1 (trasposta di B)
initializers.append(make_weight('W_Head', [10, 128]))
initializers.append(make_bias('B_Head', [10]))

nodes.append(helper.make_node(
    'Gemm',
    inputs=['flatten_out', 'W_Head', 'B_Head'],
    outputs=['output'],
    alpha=1.0,
    beta=1.0,
    transB=1 # Importante: dice a ONNX che i pesi sono [Out, In] e vanno trasposti
))

# Assemblaggio Grafo
graph = helper.make_graph(nodes, 'SimpleCNN_Native', inputs, outputs, initializers)
onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

onnx_path = os.path.join(OUTPUT_DIR, f"{BASE_NAME}.onnx")
onnx.save(onnx_model, onnx_path)
print(f"   -> ONNX Native saved: {onnx_path}")
print("   -> (Zero Transpose nodes guaranteed)")

print("\n=== FATTO ===")
