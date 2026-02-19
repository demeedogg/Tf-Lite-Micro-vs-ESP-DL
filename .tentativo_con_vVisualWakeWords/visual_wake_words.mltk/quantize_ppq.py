import os
from typing import Iterable, Tuple, List
import numpy as np # Aggiunto numpy
import onnx        # Fondamentale per leggere la shape

import torch
from torch.utils.data import DataLoader
from esp_ppq import QuantizationSettingFactory, QuantizationSetting
from esp_ppq.api import espdl_quantize_onnx

# ----------------------------------------------------------------------------
# CONFIGURAZIONE UTENTE
# ----------------------------------------------------------------------------
BATCH_SIZE = 32
DEVICE = "cpu"
TARGET = "esp32s3"
NUM_OF_BITS = 8
ONNX_PATH = "vww_float.onnx"
ESPDL_OUTPUT_PATH = "esp_dl_model/vww_quantized.espdl"

# ----------------------------------------------------------------------------
# FUNZIONI DI SUPPORTO
# ----------------------------------------------------------------------------

def collate_fn1(x: Tuple) -> torch.Tensor:
    return torch.cat([sample[0].unsqueeze(0) for sample in x], dim=0)

def collate_fn2(batch: torch.Tensor) -> torch.Tensor:
    return batch.to(DEVICE)

def get_generic_quant_setting() -> QuantizationSetting:
    quant_setting = QuantizationSettingFactory.espdl_setting()
    quant_setting.equalization = True
    quant_setting.equalization_setting.iterations = 4
    quant_setting.equalization_setting.value_threshold = 0.4
    quant_setting.equalization_setting.opt_level = 2
    quant_setting.equalization_setting.interested_layers = None
    return quant_setting

# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
if __name__ == "__main__":

    # 1. Verifica file input
    if not os.path.exists(ONNX_PATH):
        raise FileNotFoundError(f"ERRORE: Non trovo il file {ONNX_PATH}")

    # --- AUTO-SHAPE DETECTION (IL FIX FONDAMENTALE) ---
    print("🔍 Analisi input del modello ONNX...")
    model_proto = onnx.load(ONNX_PATH)
    input_tensor = model_proto.graph.input[0]

    # Estraiamo le dimensioni
    onnx_shape = []
    for d in input_tensor.type.tensor_type.shape.dim:
        # Se la dimensione è dinamica (es. "unk__0" o <=0), mettiamo 1 (batch size) o un valore default
        if d.dim_value <= 0:
            onnx_shape.append(1) # Batch size fittizia
        else:
            onnx_shape.append(d.dim_value)

    # Rimuoviamo la batch dimension (la prima) per definire l'input shape del singolo campione
    # Se onnx_shape è [1, 96, 96, 3], INPUT_SHAPE diventa [96, 96, 3]
    if len(onnx_shape) == 4:
        INPUT_SHAPE = onnx_shape[1:]
    else:
        # Fallback se la shape è strana
        INPUT_SHAPE = onnx_shape

    print(f"✅ Shape rilevata dal modello: {onnx_shape} -> Useremo input: {INPUT_SHAPE}")
    # --------------------------------------------------

    # 2. Preparazione Dataset "Fake" basato sulla shape corretta
    print(f"Generazione dataset di calibrazione random (Shape: {INPUT_SHAPE})...")

    def load_random_calibration_dataset() -> Iterable:
        # Generiamo dati random e li normalizziamo tra -1 e 1
        # IMPORTANTE: Usiamo *INPUT_SHAPE dinamica qui
        return [(torch.from_numpy(np.random.rand(*INPUT_SHAPE).astype(np.float32)) * 2 - 1, 0) for _ in range(BATCH_SIZE)]

    dataloader = DataLoader(
        dataset=load_random_calibration_dataset(),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn1
    )

    # 3. Setup Quantizzazione
    print(f"Configurazione settings per {TARGET}...")
    quant_setting = get_generic_quant_setting()

    output_dir = os.path.dirname(ESPDL_OUTPUT_PATH)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 4. Esecuzione
    print("Avvio quantizzazione...")

    # Costruiamo la input shape completa per PPQ (Batch + Input)
    ppq_input_shape = [1] + list(INPUT_SHAPE)

    quant_ppq_graph = espdl_quantize_onnx(
        onnx_import_file=ONNX_PATH,
        espdl_export_file=ESPDL_OUTPUT_PATH,
        calib_dataloader=dataloader,
        calib_steps=32,
        input_shape=ppq_input_shape,
        target=TARGET,
        num_of_bits=NUM_OF_BITS,
        collate_fn=collate_fn2,
        setting=quant_setting,
        device=DEVICE,
        error_report=True,
        skip_export=False,
        verbose=1,
    )

    print("\n-------------------------------------------------------------")
    print(f"✅ SUCCESSO! File generati in: {os.path.abspath(output_dir)}")
    print("-------------------------------------------------------------")
