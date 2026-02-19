import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from esp_ppq.api import espdl_quantize_torch
from esp_ppq import QuantizationSettingFactory

# CONFIGURAZIONE
IMG_SIZE = 96
OUTPUT_DIR = "models_out"
BASE_NAME = "resnet_tiny"
TARGET_CHIP = "esp32s3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- DEFINIZIONE ARCHITETTURA (Identica a Keras) ---
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class ResNetTiny(nn.Module):
    def __init__(self):
        super(ResNetTiny, self).__init__()
        # Input: 3 x 96 x 96
        # STEM: Stride 2 -> 48x48
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        # BLOCK 1: 32 -> 32 filters, stride 1
        self.layer1 = ResBlock(32, 32, stride=1)

        # BLOCK 2: 32 -> 64 filters, stride 2 (Output 24x24)
        self.layer2 = ResBlock(32, 64, stride=2)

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
        return x

# 1. Istanzia il modello
model = ResNetTiny()
model.eval() # Importante per BatchNorm

# 2. Crea Dataloader Dummy (Random)
# PyTorch formato: NCHW [Batch, 3, 96, 96]
x_dummy = torch.rand(50, 3, IMG_SIZE, IMG_SIZE)
y_dummy = torch.zeros(50).long()
dataset = TensorDataset(x_dummy, y_dummy)

def collate_fn(batch):
    # 'batch' è una lista di elementi (lunghezza 1 se batch_size=1)
    item = batch[0]

    # CONTROLLO ROBUSTO:
    # Caso A: Il dataset restituisce (Immagine, Label) -> Prendiamo Immagine
    if isinstance(item, (tuple, list)):
        data = item[0]
    # Caso B: Il dataset restituisce solo Immagine (Tensore)
    else:
        data = item

    # Assicuriamoci che abbia la dimensione del batch [1, 3, 96, 96]
    # Se arriva come [3, 96, 96], aggiungiamo la dimensione 0
    if data.dim() == 3:
        data = data.unsqueeze(0)

    # IMPORTANTE: Sposta i dati sulla CPU o GPU corretta se necessario
    # (Di solito per ESP-DL calibration si tiene su CPU)
    # data = data.to('cpu')

    # PPQ richiede che la funzione restituisca una LISTA di input
    return [data]

dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

# 3. Quantizzazione Diretta (Torch -> ESPDL)
print("Avvio quantizzazione diretta ESP-PPQ...")

# Usa impostazioni standard per MobileNet/ResNet
quant_setting = QuantizationSettingFactory.espdl_setting()

espdl_quantize_torch(
    model=model,
    espdl_export_file=os.path.join(OUTPUT_DIR, f"{BASE_NAME}.espdl"),
    calib_dataloader=dataloader,
    calib_steps=32,
    input_shape=[1, 3, IMG_SIZE, IMG_SIZE], # NCHW nativo di PyTorch
    target=TARGET_CHIP,
    num_of_bits=8,
    collate_fn=collate_fn,
    setting=quant_setting,
    verbose=1
)

print(f"✅ ESP-DL (Torch Direct) salvato in {OUTPUT_DIR}/{BASE_NAME}.espdl")
