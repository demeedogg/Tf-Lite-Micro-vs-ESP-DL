import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from esp_ppq.api import espdl_quantize_torch
from esp_ppq import QuantizationSettingFactory

IMG_SIZE = 96
OUTPUT_DIR = "models_out_espdl_1"
BASE_NAME = f"autoencoder_resize_conv_{IMG_SIZE}"
TARGET_CHIP = "esp32s3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

class AutoencoderResizeConv(nn.Module):
    def __init__(self):
        super(AutoencoderResizeConv, self).__init__()
        # Encoder (Identico)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True)
        )
        # Decoder (Upsample + Conv)
        self.decoder = nn.Sequential(
            # 12 -> 24
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True),

            # 24 -> 48
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(64, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(True),

            # 48 -> 96
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(32, 3, 3, stride=1, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

model = AutoencoderResizeConv()
model.eval()

# Dataloader
x_dummy = torch.rand(50, 3, IMG_SIZE, IMG_SIZE)
y_dummy = torch.zeros(50).long()
dataset = TensorDataset(x_dummy, y_dummy)

def collate_fn(batch):
    data = batch[0][0] if isinstance(batch[0], (tuple, list)) else batch[0]
    return [data.unsqueeze(0)] if data.dim() == 3 else [data]

dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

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
print(f"✅ ESP-DL Model salvato in {OUTPUT_DIR}")
