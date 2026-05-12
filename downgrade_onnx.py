import onnx

def downgrade_onnx(input_path, output_path, target_opset=11):
    model = onnx.load(input_path)
    model.opset_import[0].version = target_opset
    # Also adjust ir_version if needed. Opset 11 usually goes with IR 6 or 7.
    if target_opset <= 11:
        model.ir_version = 6
    onnx.save(model, output_path)
    print(f"Downgraded {input_path} to opset {target_opset} and saved to {output_path}")

if __name__ == "__main__":
    downgrade_onnx("RealESRGAN_x4plus.onnx", "RealESRGAN_x4plus_v11.onnx", 11)
