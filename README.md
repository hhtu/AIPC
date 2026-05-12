# ESRGAN PyTorch Example (Real Pretrained Model)

This example is based on the [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) project and uses the pretrained `RealESRGAN_x4plus.pth` checkpoint.

## License

This project is licensed under the [BSD 3-Clause License](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE).

## Project Logs

- `snpe_esrgan.md`: The full session log of the AIPC/SNPE model conversion and validation process, shared via `/chat share`.

## AIPC / SNPE Workflow

This project includes scripts to convert the PyTorch model to SNPE/DLC format and validate it on Qualcomm platforms.

### 1. Export to ONNX
```bash
python export_onnx.py
```
This generates `RealESRGAN_x4plus.onnx` with a fixed input shape of 256x256.

### 2. Run ONNX/SNPE Inference
```bash
# Run standard ONNX inference
python infer_onnx.py --input testdata/real_lr_256.jpg --output sr_onnx.png

# Run SNPE inference (using AIPC toolkit wrapper)
python aipc infer_onnx.py --input testdata/real_lr_256.jpg --output sr_snpe.png --model RealESRGAN_x4plus_v11.onnx
```

### 3. Compare Results
```bash
python compare_images.py sr_pytorch.png sr_snpe.png
```
This script calculates MSE, PSNR, and Cosine Similarity to verify that the converted model maintains high fidelity.

## Install

```bash
pip install torch pillow numpy
```

## Test Data

The test image `testdata/real_lr_256.jpg` is a 256x256 crop/resize of [American Eskimo Dog](https://commons.wikimedia.org/wiki/File:American_Eskimo_Dog.jpg) by Pleple2000, used under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
As a derivative work, `testdata/real_lr_256.jpg` is also distributed under the CC BY-SA 3.0 license.

## Run (real model)

```bash
python inference_pytorch.py \
  --input testdata/real_lr_256.jpg \
  --output out/real_sr_x4.png \
  --device cpu
```

If `weights/RealESRGAN_x4plus.pth` is missing, it is downloaded automatically.

To disable auto-download:

```bash
python inference_pytorch.py --input lr.jpg --output sr.png --no_auto_download
```

## Test

```bash
python -m unittest -v test_pytorch_esrgan.py
```
