import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from esp_ppq.api import espdl_quantize_torch
from esp_ppq import QuantizationSettingFactory

# CONFIGURAZIONE
IMG_SIZE = 96
OUTPUT_DIR = "models_out_espdl"
BASE_NAME = f"autoencoder_tiny_{IMG_SIZE}"
TARGET_CHIP = "esp32s3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- DEFINIZIONE MODELLO (Custom nn.Module) ---
class TinyAutoencoder(nn.Module):
    def __init__(self):
        super(TinyAutoencoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            # 3 -> 32
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            # 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True)
        )

        # Decoder (Mirroring with ConvTranspose2d)
        self.decoder = nn.Sequential(
            # 128 -> 64
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # 64 -> 32
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            # 32 -> 3 (Output)
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.Sigmoid() # Output [0, 1]
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# 1. Istanzia Modello
print("Creazione TinyAutoencoder PyTorch...")
model = TinyAutoencoder()
model.eval()

# 2. Dataloader Dummy (NCHW)
x_dummy = torch.rand(50, 3, IMG_SIZE, IMG_SIZE)
# Per l'autoencoder, la label 'y' non serve per la quantizzazione, ma il dataloader la richiede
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
