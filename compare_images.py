import numpy as np
from PIL import Image
import sys

def main():
    if len(sys.argv) < 3:
        print("Usage: python compare_images.py img1 img2")
        return

    img1 = np.array(Image.open(sys.argv[1])).astype(np.float32) / 255.0
    img2 = np.array(Image.open(sys.argv[2])).astype(np.float32) / 255.0

    if img1.shape != img2.shape:
        print(f"Error: Image shapes differ {img1.shape} vs {img2.shape}")
        return

    mse = np.mean((img1 - img2) ** 2)
    psnr = 20 * np.log10(1.0 / np.sqrt(mse)) if mse > 0 else 100
    
    # Cosine similarity
    img1_flat = img1.flatten()
    img2_flat = img2.flatten()
    cos_sim = np.dot(img1_flat, img2_flat) / (np.linalg.norm(img1_flat) * np.linalg.norm(img2_flat))

    print(f"MSE: {mse:.6f}")
    print(f"PSNR: {psnr:.2f} dB")
    print(f"Cosine Similarity: {cos_sim:.6f}")

    if cos_sim >= 0.99:
        print("RESULT: PASS")
    else:
        print("RESULT: FAIL")

if __name__ == "__main__":
    main()
