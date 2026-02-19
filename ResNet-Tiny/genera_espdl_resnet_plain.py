import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from esp_ppq.api import espdl_quantize_torch
from esp_ppq import QuantizationSettingFactory

# CONFIGURAZIONE
IMG_SIZE = 96
OUTPUT_DIR = "models_out_espdl"
BASE_NAME = "resnet_tiny_plain"
TARGET_CHIP = "esp32s3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- DEFINIZIONE ARCHITETTURA PLAIN (Senza Skip Connections) ---
class PlainBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(PlainBlock, self).__init__()
        # Conv 1
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # Conv 2
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # NOTA: Rimossa self.shortcut

    def forward(self, x):
        # Primo step
        out = self.relu(self.bn1(self.conv1(x)))
        # Secondo step
        out = self.bn2(self.conv2(out))

        # NOTA: Rimossa addizione (out += self.shortcut(x))

        out = self.relu(out)
        return out

class PlainNetTiny(nn.Module):
    def __init__(self):
        super(PlainNetTiny, self).__init__()
        # STEM
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        # BLOCK 1 Plain
        self.layer1 = PlainBlock(32, 32, stride=1)

        # BLOCK 2 Plain
        self.layer2 = PlainBlock(32, 64, stride=2)

        # HEAD
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        # Softmax opzionale, per coerenza con il benchmark tflite rimuoviamola o lasciamola raw
        return x

# 1. Istanzia e prepara
model = PlainNetTiny()
model.eval()

# 2. Dataloader Dummy
x_dummy = torch.rand(50, 3, IMG_SIZE, IMG_SIZE)
y_dummy = torch.zeros(50).long()
dataset = TensorDataset(x_dummy, y_dummy)

def collate_fn(batch):
    item = batch[0]
    if isinstance(item, (tuple, list)):
        data = item[0]
    else:
        data = item
    if data.dim() == 3:
        data = data.unsqueeze(0)
    return [data]

dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

# 3. Quantizzazione
print("Avvio quantizzazione PlainNet per ESP-DL...")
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

print(f"✅ ESP-DL Plain salvato in {OUTPUT_DIR}/{BASE_NAME}.espdl")
