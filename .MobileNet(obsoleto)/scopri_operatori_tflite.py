#va usato con il file .tflite all'interno della cartella dello script , sennò non lo trova

import tensorflow as tf
import os

# Percorso del tuo modello
model_path = "../mobilenet_v1_0.25_224_quant_int8.tflite"

if not os.path.exists(model_path):
    print(f"Errore: Non trovo il file {model_path}")
    exit()

try:
    interpreter = tf.lite.Interpreter(model_path=model_path)

    # Questo metodo interno restituisce i dettagli di ogni nodo del grafo
    # Non richiede allocate_tensors() per la sola ispezione
    op_details = interpreter._get_ops_details()

    seen_ops = set()
    print("\n--- Operatori Trovati nel Modello ---")
    print(f"File: {model_path}\n")

    print("// Copia questo nel tuo main.cpp:")
    print(f"static tflite::MicroMutableOpResolver<20> resolver; // Dimensione aumentata per sicurezza")


#che merda di script , fa un check solo per match, non va a vedere lui che operatori chiede
    for op in op_details:
        op_name = op['op_name']
        if op_name not in seen_ops:
            seen_ops.add(op_name)

            # Mapping manuale dei nomi più comuni da Python a C++ Micro
            cpp_func = ""
            if op_name == "CONV_2D": cpp_func = "AddConv2D"
            elif op_name == "DEPTHWISE_CONV_2D": cpp_func = "AddDepthwiseConv2D"
            elif op_name == "AVERAGE_POOL_2D": cpp_func = "AddAveragePool2D"
            elif op_name == "MAX_POOL_2D": cpp_func = "AddMaxPool2D"
            elif op_name == "SOFTMAX": cpp_func = "AddSoftmax"
            elif op_name == "RESHAPE": cpp_func = "AddReshape"
            elif op_name == "MEAN": cpp_func = "AddMean"
            elif op_name == "SHAPE": cpp_func = "AddShape"
            elif op_name == "ADD": cpp_func = "AddAdd"
            elif op_name == "MUL": cpp_func = "AddMul"
            elif op_name == "SUB": cpp_func = "AddSub"
            elif op_name == "QUANTIZE": cpp_func = "AddQuantize"
            elif op_name == "DEQUANTIZE": cpp_func = "AddDequantize"
            elif op_name == "LOGISTIC": cpp_func = "AddLogistic"
            elif op_name == "CONCATENATION": cpp_func = "AddConcatenation"
            elif op_name == "PAD": cpp_func = "AddPad"
            elif op_name == "STRIDED_SLICE": cpp_func = "AddStridedSlice"
            elif op_name == "PACK": cpp_func = "AddPack"
            else: cpp_func = f"// TODO: Trova funzione per {op_name}"

            print(f"resolver.{cpp_func}();")

    print("\n-------------------------------------")

except Exception as e:
    print(f"Errore: {e}")
