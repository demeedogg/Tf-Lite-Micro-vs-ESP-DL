import torch
import torch.nn as nn
import os
from torch.utils.data import DataLoader, TensorDataset
from esp_ppq.api import espdl_quantize_torch
from esp_ppq import QuantizationSettingFactory

# CONFIGURAZIONE
IMG_SIZE = 96
ALPHA = 0.25
OUTPUT_DIR = "models_out_espdl_1"
BASE_NAME = f"mobilenet_v1_{ALPHA}_{IMG_SIZE}_1"
TARGET_CHIP = "esp32s3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- ARCHITETTURA RIGOROSA (ReLU6) ---
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True) # <--- FIX: ReLU6 come Keras
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True) # <--- FIX: ReLU6 come Keras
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
            nn.ReLU6(inplace=True) # <--- FIX: ReLU6
        )

        layers_cfg = [
            (ch(32),  ch(64),  1), (ch(64),  ch(128), 2),
            (ch(128), ch(128), 1), (ch(128), ch(256), 2),
            (ch(256), ch(256), 1), (ch(256), ch(512), 2),
            (ch(512), ch(512), 1), (ch(512), ch(512), 1),
            (ch(512), ch(512), 1), (ch(512), ch(512), 1),
            (ch(512), ch(512), 1), (ch(512), ch(1024), 2),
            (ch(1024), ch(1024), 1)
        ]

        self.layers = nn.ModuleList()
        current_ch = ch(32)
        for _, out_ch, stride in layers_cfg:
            self.layers.append(DepthwiseSeparableConv(current_ch, out_ch, stride))
            current_ch = out_ch

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(ch(1024), num_classes)
        # Niente Softmax neanche qui, output Logits diretti

    def forward(self, x):
        x = self.stem(x)
        for layer in self.layers:
            x = layer(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# Pipeline Standard
print("Creazione modello PyTorch (ReLU6)...")
model = MobileNetV1(alpha=ALPHA)
model.eval()

x_dummy = torch.rand(50, 3, IMG_SIZE, IMG_SIZE)
dataset = TensorDataset(x_dummy, torch.zeros(50).long())

def collate_fn(batch):
    return [batch[0][0].unsqueeze(0)]

dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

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
print(f"✅ ESP-DL Corretto salvato in {OUTPUT_DIR}")
