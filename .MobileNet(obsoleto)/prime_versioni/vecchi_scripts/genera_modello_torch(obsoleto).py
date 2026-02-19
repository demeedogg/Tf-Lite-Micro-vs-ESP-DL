import torch
import torch.nn as nn
import onnx
import os

# Configurazione
IMG_SIZE = 224
ALPHA = 0.25
ONNX_PATH = os.path.join("..", f"mobilenet_v1_nchw_{ALPHA}.onnx")

print(f"--- Generazione MobileNetV1 PyTorch (Alpha={ALPHA}, NCHW) ---")

class MobileNetV1(nn.Module):
    def __init__(self, alpha=1.0, num_classes=1000):
        super(MobileNetV1, self).__init__()

        def conv_bn(inp, oup, stride):
            return nn.Sequential(
                nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU(inplace=True)
            )

        def conv_dw(inp, oup, stride):
            return nn.Sequential(
                # Depthwise
                nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.ReLU(inplace=True),
                # Pointwise
                nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU(inplace=True),
            )

        self.model = nn.Sequential(
            conv_bn(3, int(32 * alpha), 2),
            conv_dw(int(32 * alpha), int(64 * alpha), 1),
            conv_dw(int(64 * alpha), int(128 * alpha), 2),
            conv_dw(int(128 * alpha), int(128 * alpha), 1),
            conv_dw(int(128 * alpha), int(256 * alpha), 2),
            conv_dw(int(256 * alpha), int(256 * alpha), 1),
            conv_dw(int(256 * alpha), int(512 * alpha), 2),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(1024 * alpha), 2),
            conv_dw(int(1024 * alpha), int(1024 * alpha), 1),
            # Usa GlobalAveragePool esplicito che è più sicuro per ONNX < 13
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(int(1024 * alpha), num_classes)

    def forward(self, x):
        x = self.model(x)
        x = x.flatten(1) # Flatten moderno invece di view
        x = self.fc(x)
        return x

# 1. Istanzia
model = MobileNetV1(alpha=ALPHA)
model.eval()

# 2. Esporta in ONNX (Opset 11)
# Input dummy NCHW: [1, 3, 224, 224]
dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

# MODIFICA IMPORTANTE: opset_version=11
# Questo evita il bug di conversione della versione 18->13
torch.onnx.export(
    model,
    dummy_input,
    ONNX_PATH,
    input_names=['input'],
    output_names=['output'],
    opset_version=11
)

print(f"-> Salvato ONNX (Opset 11) in: {ONNX_PATH}")
