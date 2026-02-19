import os
import torch
from torch.utils.data import DataLoader, TensorDataset
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq import QuantizationSettingFactory

# CONFIGURAZIONE
IMG_SIZE = 224
ALPHA = 0.25
BATCH_SIZE = 1

# Percorsi
ONNX_PATH = os.path.join("..", f"mobilenet_v1_nchw_{ALPHA}.onnx")
ESPDL_PATH = os.path.join("..", f"mobilenet_v1_nchw_{ALPHA}.espdl")
TARGET_CHIP = "esp32s3"

print(f"--- Quantizzazione PPQ (Workflow PyTorch NCHW) per {TARGET_CHIP} ---")
print(f"Input: {ONNX_PATH}")

# 1. Dataset (Formato NCHW: [Channels, H, W])
# Generiamo dati casuali già nel formato corretto
x_data = torch.rand(50, 3, IMG_SIZE, IMG_SIZE)
y_data = torch.zeros(50)
dataset = TensorDataset(x_data, y_data)

def collate_fn(batch):
    # Ritorna semplicemente il batch su CPU/GPU
    # batch[0][0] estrae il tensore x dalla tupla (x,y)
    return [batch[0][0].unsqueeze(0)]

dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# 2. Configurazione "Safe" (MinMax)
# Manteniamo MinMax per evitare errori di esponenti su modelli piccoli
quant_setting = QuantizationSettingFactory.espdl_setting()
quant_setting.quantize_activation_setting.calib_algorithm = 'minmax'
quant_setting.quantize_parameter_setting.calib_algorithm = 'minmax'
quant_setting.equalization = False

# 3. Quantizzazione
print("Avvio quantizzazione...")

quant_ppq_graph = espdl_quantize_onnx(
    onnx_import_file=ONNX_PATH,
    espdl_export_file=ESPDL_PATH,
    calib_dataloader=dataloader,
    calib_steps=32,
    input_shape=[1, 3, IMG_SIZE, IMG_SIZE], # NCHW nativo e corretto
    target=TARGET_CHIP,
    num_of_bits=8,
    collate_fn=collate_fn,
    setting=quant_setting,
    error_report=True, # Riattiviamolo per curiosità
    verbose=1
)

print(f"\nFatto! Modello ESP-DL ottimizzato salvato in: {ESPDL_PATH}")
