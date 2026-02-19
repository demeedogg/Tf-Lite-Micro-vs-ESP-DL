import argparse
import torch
import onnx
from torch.utils.data import DataLoader, TensorDataset
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq import QuantizationSettingFactory

def quantize_onnx(onnx_path, output_path, target_chip):
    print(f"Caricamento modello ONNX: {onnx_path}")
    onnx_model = onnx.load(onnx_path)

    # Ispezione automatica dell'input shape
    # Assumiamo che il grafo abbia 1 solo input principale
    input_tensor = onnx_model.graph.input[0]
    input_shape = [d.dim_value for d in input_tensor.type.tensor_type.shape.dim]

    # Fix per dimensioni dinamiche (se c'è un 'DimValue' che è 0 o mancante, mettiamo 1)
    # Esempio: [Batch, 3, 224, 224] -> Se Batch è dinamico (0), lo forziamo a 1
    safe_shape = []
    for d in input_shape:
        if d <= 0: safe_shape.append(1)
        else: safe_shape.append(d)

    print(f"Shape rilevata: {input_shape} -> Usata per calibrazione: {safe_shape}")

    # Generazione Dataset Casuale basato sulla shape rilevata
    # Attenzione: ONNX da PyTorch è NCHW, da TF/Keras convertito male potrebbe essere NHWC.
    # ESP-PPQ si aspetta NCHW. Se la shape ha il canale (3) alla fine, dobbiamo stare attenti.
    # Assumiamo NCHW per modelli ottimizzati ESP-DL.

    # Creiamo dati dummy
    x_data = torch.rand(50, *safe_shape[1:]) # [50, C, H, W] (il primo è batch)
    y_data = torch.zeros(50)
    dataset = TensorDataset(x_data, y_data)

    def collate_fn(batch):
        return [batch[0][0].unsqueeze(0)]

    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    # Configurazione MinMax (più sicura per modelli generici)
    quant_setting = QuantizationSettingFactory.espdl_setting()
    quant_setting.quantize_activation_setting.calib_algorithm = 'minmax'
    quant_setting.quantize_parameter_setting.calib_algorithm = 'minmax'
    quant_setting.equalization = False

    print(f"Avvio quantizzazione per {target_chip}...")
    espdl_quantize_onnx(
        onnx_import_file=onnx_path,
        espdl_export_file=output_path,
        calib_dataloader=dataloader,
        calib_steps=32,
        input_shape=safe_shape,
        target=target_chip,
        num_of_bits=8,
        collate_fn=collate_fn,
        setting=quant_setting,
        error_report=False,
        verbose=1
    )
    print(f"Modello ESPDL salvato: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('input_onnx', type=str)
    parser.add_argument('output_espdl', type=str)
    parser.add_argument('--chip', type=str, default='esp32s3', help='Target chip (esp32s3, esp32c3)')

    args = parser.parse_args()
    quantize_onnx(args.input_onnx, args.output_espdl, args.chip)
