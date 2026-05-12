import argparse
import numpy as np
import onnxruntime as ort
from pathlib import Path
from PIL import Image

def preprocess(img_path, input_shape=(256, 256)):
    img = Image.open(img_path).convert("RGB")
    img = img.resize(input_shape, Image.BICUBIC)
    arr = np.array(img).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1)) # HWC to CHW
    arr = np.expand_dims(arr, 0) # CHW to NCHW
    return arr

def postprocess(arr, output_path):
    arr = np.squeeze(arr, 0) # NCHW to CHW
    arr = np.transpose(arr, (1, 2, 0)) # CHW to HWC
    arr = (arr * 255.0).round().clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    img.save(output_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="RealESRGAN_x4plus_v11.onnx")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    # Preprocess
    input_data = preprocess(args.input)
    
    # Inference
    # When running with 'python aipc', 'onnxruntime' is hot-patched to use QAIRT
    session = ort.InferenceSession(args.model)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    print(f"Running inference with {args.model}...")
    outputs = session.run([output_name], {input_name: input_data})
    
    # Postprocess
    postprocess(outputs[0], args.output)
    print(f"Saved super-resolved image to {args.output}")

if __name__ == "__main__":
    main()
