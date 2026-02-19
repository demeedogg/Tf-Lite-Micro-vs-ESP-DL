import torch
import torch.nn as nn
import os
import glob
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
import torchvision.transforms as transforms
from esp_ppq.api import espdl_quantize_torch
from esp_ppq import QuantizationSettingFactory

# CONFIGURAZIONE
IMG_SIZE = 96
ALPHA = 0.25
OUTPUT_DIR = "models_out_espdl_dataset"
DATASET_DIR = "./dataset"  # <--- Cartella immagini
BASE_NAME = f"mobilenet_v1_dataset_{ALPHA}_{IMG_SIZE}"
TARGET_CHIP = "esp32s3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- DEFINIZIONE ARCHITETTURA MOBILENET V1 ---
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True)
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class MobileNetV1(nn.Module):
    def __init__(self, alpha=0.25, num_classes=1000):
        super().__init__()
        def ch(v): return int(v * alpha)

        self.stem = nn.Sequential(
            nn.Conv2d(3, ch(32), 3, 2, 1, bias=False),
            nn.BatchNorm2d(ch(32)),
            nn.ReLU6(inplace=True)
        )

        layers_cfg = [
            (ch(32),  ch(64),  1),
            (ch(64),  ch(128), 2),
            (ch(128), ch(128), 1),
            (ch(128), ch(256), 2),
            (ch(256), ch(256), 1),
            (ch(256), ch(512), 2),
            (ch(512), ch(512), 1),
            (ch(512), ch(512), 1),
            (ch(512), ch(512), 1),
            (ch(512), ch(512), 1),
            (ch(512), ch(512), 1),
            (ch(512), ch(1024), 2),
            (ch(1024), ch(1024), 1)
        ]

        self.layers = nn.ModuleList()
        current_ch = ch(32)
        for _, out_ch, stride in layers_cfg:
            self.layers.append(DepthwiseSeparableConv(current_ch, out_ch, stride))
            current_ch = out_ch

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(ch(1024), num_classes)

    def forward(self, x):
        x = self.stem(x)
        for layer in self.layers:
            x = layer(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# 1. Istanzia Modello
print("Creazione modello PyTorch NCHW...")
model = MobileNetV1(alpha=ALPHA)
model.eval()

# 2. Caricamento Dataset Reale (Immagini)
print(f"Caricamento immagini da {DATASET_DIR}...")

# Cerca file jpg, jpeg, png
image_paths = []
for ext in ['*.jpg', '*.jpeg', '*.png']:
    image_paths.extend(glob.glob(os.path.join(DATASET_DIR, ext)))

if not image_paths:
    raise FileNotFoundError(f"Nessuna immagine trovata in {DATASET_DIR}")

# Trasformazione: Resize -> Tensor (HWC->CHW, 0-255 -> 0.0-1.0)
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

tensor_list = []
for p in image_paths[:100]: # Limitiamo a 100 max per sicurezza
    img = Image.open(p).convert('RGB')
    tensor_list.append(transform(img))

# Stack in un unico tensore [N, 3, 96, 96]
x_real = torch.stack(tensor_list)
y_dummy = torch.zeros(len(x_real)).long() # Label dummy

print(f"Dataset caricato: {x_real.shape}") # Dovrebbe essere [50, 3, 96, 96]
dataset = TensorDataset(x_real, y_dummy)

def collate_fn(batch):
    # Ritorna lista di tensori NCHW [1, 3, 96, 96]
    data = batch[0][0].unsqueeze(0)
    return [data]

dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

# 3. Quantizzazione
print(f"Avvio quantizzazione diretta per {TARGET_CHIP}...")
quant_setting = QuantizationSettingFactory.espdl_setting()

espdl_quantize_torch(
    model=model,
    espdl_export_file=os.path.join(OUTPUT_DIR, f"{BASE_NAME}.espdl"),
    calib_dataloader=dataloader,
    calib_steps=len(dataloader), # Usa tutte le immagini trovate
    input_shape=[1, 3, IMG_SIZE, IMG_SIZE],
    target=TARGET_CHIP,
    num_of_bits=8,
    collate_fn=collate_fn,
    setting=quant_setting,
    verbose=1
)

print(f"✅ ESP-DL (Torch Direct) salvato in {OUTPUT_DIR}/{BASE_NAME}.espdl")
