import os
import torch
import torch.nn as nn
from torchvision.models import squeezenet1_1
from torch.utils.data import DataLoader, TensorDataset
from esp_ppq.api import espdl_quantize_torch
from esp_ppq import QuantizationSettingFactory

# CONFIGURAZIONE
IMG_SIZE = 96
OUTPUT_DIR = "models_out_espdl"
BASE_NAME = f"squeezenet_{IMG_SIZE}"
TARGET_CHIP = "esp32s3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Carica Modello Torchvision
print("Caricamento SqueezeNet v1.1 Torchvision...")
model = squeezenet1_1(weights=None) # Pesi random per benchmark

# --- CHIRURGIA DEL CLASSIFIER ---
# Il classifier originale è:
# Sequential(
#   (0): Dropout(p=0.5, inplace=False)
#   (1): Conv2d(512, 1000, kernel_size=(1, 1), stride=(1, 1))
#   (2): ReLU(inplace=True)
#   (3): AdaptiveAvgPool2d(output_size=(1, 1))
# )
#
# Dobbiamo rimuovere Dropout (0) e ReLU (2) se vogliamo output "raw" identico a Keras,
# oppure tenere ReLU se serve, ma per benchmark puro meglio rimuovere tutto tranne Conv e Pool.

final_conv = nn.Conv2d(512, 1000, kernel_size=1)
# Copiamo i pesi (anche se random, per coerenza) dalla conv originale
final_conv.weight = model.classifier[1].weight
final_conv.bias = model.classifier[1].bias

# Ricostruiamo il classifier: Solo Conv -> Pool
model.classifier = nn.Sequential(
    final_conv,
    nn.AdaptiveAvgPool2d((1, 1))
)

model.eval()

# 2. Setup Dataloader (NCHW)
x_dummy = torch.rand(50, 3, IMG_SIZE, IMG_SIZE)
y_dummy = torch.zeros(50).long()
dataset = TensorDataset(x_dummy, y_dummy)

def collate_fn(batch):
    item = batch[0]
    data = item[0] if isinstance(item, (tuple, list)) else item
    if data.dim() == 3:
        data = data.unsqueeze(0)
    return [data]

dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

# 3. Quantizzazione
print("Avvio quantizzazione ESP-PPQ...")
quant_setting = QuantizationSettingFactory.espdl_setting()

espdl_quantize_torch(
    model=model,
    espdl_export_file=os.path.join(OUTPUT_DIR, f"{BASE_NAME}.espdl"),
    calib_dataloader=dataloader,
    calib_steps=32,
    input_shape=[1, 3, IMG_SIZE, IMG_SIZE],
    target=TARGET_CHIP,
    num_of_bits=8,
    collate_fn=collate_fn,
    setting=quant_setting,
    verbose=1
)

print(f"✅ ESP-DL Model salvato in: {OUTPUT_DIR}/{BASE_NAME}.espdl")
