import torch
import torchvision.models as models
import os

# Parametri
IMG_SIZE = 224
# MobileNetV2 standard di torchvision è width_mult=1.0
MODEL_NAME = "mobilenet_v2_1.0_224"
ONNX_PATH = os.path.join("..", "models_generated", f"{MODEL_NAME}.onnx")

print(f"Generazione {MODEL_NAME} (PyTorch)...")

# Carichiamo MobileNetV2 pre-addestrata
# (PyTorch ha già l'architettura pronta, inutile ridefinirla a mano se standard)
model = models.mobilenet_v2(pretrained=True)
model.eval()

# Dummy input NCHW
dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

# Export ONNX (Opset 11)
torch.onnx.export(
    model,
    dummy_input,
    ONNX_PATH,
    input_names=['input'],
    output_names=['output'],
    opset_version=11,
    # Aggiungi questo per tentare di forzare l'inclusione (funziona su versioni recenti)
    export_params=True
)

# SE CONTINUA A SEPARARLI:
# Usa la libreria onnx per fare il "merge" dopo l'export
import onnx
from onnx.external_data_helper import load_external_data_for_model, convert_model_to_external_data

print("Verifica file unico...")
model_proto = onnx.load(ONNX_PATH)
# Se i dati sono esterni, questo li ricarica nel protobuf
onnx.load_external_data_for_model(model_proto, base_dir=os.path.dirname(ONNX_PATH))

# Salviamo forzatamente tutto in un file
# (Attenzione: se è >2GB fallisce, ma 13MB è ok)
final_path = ONNX_PATH  # Sovrascriviamo
with open(final_path, "wb") as f:
    f.write(model_proto.SerializeToString())

print(f"-> ONNX salvato (File Unico) in: {final_path}")
