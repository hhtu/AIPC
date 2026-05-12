import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from inference_pytorch import build_model, load_checkpoint

def main():
    device = torch.device("cpu")
    model = build_model().to(device)
    
    ckpt_path = Path("weights/RealESRGAN_x4plus.pth")
    if not ckpt_path.exists():
        from inference_pytorch import maybe_download_default_checkpoint
        maybe_download_default_checkpoint(ckpt_path)
    
    load_checkpoint(model, ckpt_path, device)
    model.eval()
    
    dummy_input = torch.randn(1, 3, 256, 256, device=device)
    onnx_path = "RealESRGAN_x4plus.onnx"
    
    print(f"Exporting model to {onnx_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output']
    )
    print("Export complete.")

    import onnx
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX checker passed.")

if __name__ == "__main__":
    main()
