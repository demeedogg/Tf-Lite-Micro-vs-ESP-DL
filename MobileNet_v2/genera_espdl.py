import os
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
from torch.utils.data import DataLoader, TensorDataset
from esp_ppq.api import espdl_quantize_torch
from esp_ppq import QuantizationSettingFactory

# CONFIGURAZIONE
IMG_SIZE = 96
ALPHA = 0.5
OUTPUT_DIR = "models_out_espdl"
BASE_NAME = f"mobilenet_v2_{ALPHA}_{IMG_SIZE}"
TARGET_CHIP = "esp32s3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Costruzione Modello via Torchvision
print(f"Costruzione MobileNetV2 Torchvision (Alpha={ALPHA})...")

# width_mult corrisponde all'alpha di Keras
model = mobilenet_v2(weights=None, width_mult=ALPHA)

# --- MODIFICA CHIRURGICA ---
# La struttura originale di mobilenet_v2 in torchvision è:
# model.features (Backbone)
# model.classifier (Dropout + Linear)
#
# Noi vogliamo togliere il Dropout per avere una rete pulita identica a Keras.
# L'ultimo canale di MobileNetV2 con alpha 0.35 è solitamente 1280 (non scala linearmente in uscita)
# o cambia in base all'implementazione. Leggiamo dinamicamente in_features.

in_features = model.classifier[1].in_features # Prende la dimensione di ingresso del Linear originale

# Sostituiamo il "classifier" (che era Sequential(Dropout, Linear)) con solo Linear
model.classifier = nn.Sequential(
    nn.Linear(in_features, 1000)
)

# Impostiamo in modalità valutazione (spegne dropout/batchnorm training)
model.eval()

# 2. Setup Dataloader Dummy (NCHW per PyTorch)
# [Batch, Canali, Altezza, Larghezza] -> [1, 3, 96, 96]
print("Generazione dati dummy NCHW...")
x_dummy = torch.rand(50, 3, IMG_SIZE, IMG_SIZE)
y_dummy = torch.zeros(50).long()
dataset = TensorDataset(x_dummy, y_dummy)

def collate_fn(batch):
    # Standard collate per PPQ
    item = batch[0]
    if isinstance(item, (tuple, list)):
        data = item[0]
    else:
        data = item
    if data.dim() == 3:
        data = data.unsqueeze(0)
    return [data]

dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

# 3. Quantizzazione ESP-DL
print("Avvio quantizzazione ESP-PPQ...")
quant_setting = QuantizationSettingFactory.espdl_setting()

# Opzionale: Se vuoi vedere il grafico, verbose=1
espdl_quantize_torch(
    model=model,
    espdl_export_file=os.path.join(OUTPUT_DIR, f"{BASE_NAME}.espdl"),
    calib_dataloader=dataloader,
    calib_steps=32,
    input_shape=[1, 3, IMG_SIZE, IMG_SIZE], # NCHW
    target=TARGET_CHIP,
    num_of_bits=8,
    collate_fn=collate_fn,
    setting=quant_setting,
    verbose=1
)

print(f"✅ ESP-DL Model salvato in: {OUTPUT_DIR}/{BASE_NAME}.espdl")
