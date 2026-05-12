#!/usr/bin/env python3
import argparse
import urllib.request
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

REAL_ESRGAN_X4PLUS_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
DEFAULT_CHECKPOINT = Path("weights/RealESRGAN_x4plus.pth")


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, num_feat: int = 64, num_block: int = 23, num_grow_ch: int = 32, scale: int = 4):
        super().__init__()
        if scale != 4:
            raise ValueError(f"This pretrained example supports x4 only, got x{scale}")

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


def build_model() -> RRDBNet:
    return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)


def extract_state_dict(ckpt: object) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for k in ("params_ema", "params", "state_dict"):
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
        if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return ckpt  # already a state dict
    raise ValueError("Unsupported checkpoint format")


def maybe_download_default_checkpoint(ckpt_path: Path) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading pretrained model to {ckpt_path} ...")
    urllib.request.urlretrieve(REAL_ESRGAN_X4PLUS_URL, ckpt_path)


def load_checkpoint(model: nn.Module, ckpt: Path, device: torch.device) -> None:
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    state = torch.load(ckpt, map_location=device)
    state_dict = extract_state_dict(state)
    model.load_state_dict(state_dict, strict=True)


@torch.no_grad()
def run_tensor(model: nn.Module, lr: torch.Tensor, clamp: bool = True) -> torch.Tensor:
    model.eval()
    sr = model(lr)
    if clamp:
        sr = sr.clamp(0.0, 1.0)
    return sr


def load_image_as_tensor(path: Path, device: torch.device) -> torch.Tensor:
    if Image is None:
        raise RuntimeError("Pillow is required for image I/O. Install with: pip install pillow")
    img = Image.open(path).convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def save_tensor_as_image(t: torch.Tensor, path: Path) -> None:
    if Image is None:
        raise RuntimeError("Pillow is required for image I/O. Install with: pip install pillow")
    arr = (t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
    Image.fromarray(arr).save(path)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ESRGAN PyTorch inference with real pretrained weights")
    p.add_argument("--input", type=Path, required=True, help="Input low-resolution image path")
    p.add_argument("--output", type=Path, required=True, help="Output super-resolved image path")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Checkpoint path (default: weights/RealESRGAN_x4plus.pth)")
    p.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    p.add_argument("--no_auto_download", action="store_true", help="Fail if checkpoint is missing instead of downloading official weights")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    device = torch.device(args.device)

    model = build_model().to(device)

    if not args.checkpoint.exists() and not args.no_auto_download:
        maybe_download_default_checkpoint(args.checkpoint)
    load_checkpoint(model, args.checkpoint, device)

    lr = load_image_as_tensor(args.input, device)
    sr = run_tensor(model, lr, clamp=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_tensor_as_image(sr, args.output)

    h, w = lr.shape[-2:]
    oh, ow = sr.shape[-2:]
    print(f"Saved {args.output} ({w}x{h} -> {ow}x{oh}) using {args.checkpoint}")


if __name__ == "__main__":
    main()
