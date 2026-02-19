import tensorflow as tf
import numpy as np
import argparse
import os

def representative_data_gen(input_shape):
    def gen():
        for _ in range(100):
            # Genera dati casuali con la forma corretta
            # Assumiamo float32 e range [0, 1] o [-1, 1], tipico per le immagini
            data = np.random.rand(*input_shape).astype(np.float32)
            yield [data]
    return gen

def quantize_tflite(model_path, output_path):
    print(f"Quantizzazione di {model_path}...")

    # Carica il modello TFLite per ispezionare l'input shape
    interpreter = tf.lite.Interpreter(model_path=model_path)
    input_details = interpreter.get_input_details()
    input_shape = input_details[0]['shape'] # Prende la shape del primo input
    print(f"Input shape rilevato: {input_shape}")

    # Per quantizzare un .tflite già esistente (float), dobbiamo ricaricarlo come se fosse un grafo
    # Purtroppo TFLite Converter da .tflite a .tflite quantizzato è limitato.
    # La via MIGLIORE è partire dal SavedModel o Keras Model se possibile.
    # MA, se abbiamo SOLO il .tflite, possiamo provare a usare tf.lite.TFLiteConverter.from_saved_model
    # SE il modello originale non è disponibile, questo script assume che tu abbia il modello Keras/SavedModel
    # o che stiamo facendo una conversione "dummy" per test.

    # PER SEMPLIFICARE E RENDERE GENERIO:
    # In questo contesto specifico, dato che stiamo generando noi i modelli,
    # è molto meglio quantizzare DURANTE la conversione da Keras/SavedModel.
    # Se vuoi quantizzare un .tflite ESISTENTE float32 senza sorgente, è complesso e spesso non supportato bene.

    # MODIFICA STRATEGICA: Questo script ora si aspetta un percorso a un SAVED_MODEL (cartella)
    # o un file Keras (.h5, .keras) per generare il TFLite quantizzato.
    # Se gli passi un .tflite, ti avviserà.

    if model_path.endswith('.tflite'):
        print("ATTENZIONE: La quantizzazione post-training completa richiede il modello originale (SavedModel o Keras).")
        print("Non è possibile quantizzare accuratamente un .tflite float32 in int8 senza il grafo originale.")
        return

    converter = tf.lite.TFLiteConverter.from_saved_model(model_path) # O from_keras_model se carichi lo script

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen(input_shape)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_quant_model = converter.convert()

    with open(output_path, 'wb') as f:
        f.write(tflite_quant_model)
    print(f"Modello quantizzato salvato in: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Quantizza un modello TF/Keras in TFLite Int8.')
    parser.add_argument('input_model', type=str, help='Percorso al SavedModel (cartella) o file Keras')
    parser.add_argument('output_model', type=str, help='Percorso di output per il .tflite')

    args = parser.parse_args()

    # Hack per dedurre la shape se passiamo una cartella SavedModel (richiede caricamento)
    # Per semplicità, in questo script generico, hardcodiamo una shape di default o la chiediamo.
    # Miglioramento: Caricare il modello e ispezionarlo.
    try:
        model = tf.saved_model.load(args.input_model)
        concrete_func = model.signatures[tf.saved_model.DEFAULT_SERVING_SIGNATURE_DEF_KEY]
        input_shape = concrete_func.inputs[0].shape
        # Gestione None nella shape (batch size)
        input_shape = [1 if d is None else d for d in input_shape]

        print(f"Shape rilevata dal SavedModel: {input_shape}")

        converter = tf.lite.TFLiteConverter.from_saved_model(args.input_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_data_gen(input_shape)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

        tflite_model = converter.convert()
        with open(args.output_model, 'wb') as f:
            f.write(tflite_model)
        print(f"Salvataggio completato: {args.output_model}")

    except Exception as e:
        print(f"Errore: {e}")
