import tempfile
import unittest
from pathlib import Path

import torch

from inference_pytorch import RRDBNet, extract_state_dict, load_checkpoint, run_tensor


class TestESRGANPyTorch(unittest.TestCase):
    def test_forward_shape_x4(self):
        model = RRDBNet(num_feat=16, num_block=2, num_grow_ch=8, scale=4)
        lr = torch.rand(1, 3, 24, 40)
        sr = run_tensor(model, lr)
        self.assertEqual(sr.shape, (1, 3, 96, 160))

    def test_output_clamp_range(self):
        model = RRDBNet(num_feat=16, num_block=1, num_grow_ch=8, scale=4)
        lr = torch.ones(1, 3, 8, 8)
        sr = run_tensor(model, lr, clamp=True)
        self.assertGreaterEqual(sr.min().item(), 0.0)
        self.assertLessEqual(sr.max().item(), 1.0)

    def test_extract_state_dict_params_ema(self):
        sd = {"a": torch.tensor([1.0])}
        ckpt = {"params_ema": sd}
        self.assertIs(extract_state_dict(ckpt), sd)

    def test_checkpoint_roundtrip(self):
        model_a = RRDBNet(num_feat=16, num_block=1, num_grow_ch=8, scale=4)
        model_b = RRDBNet(num_feat=16, num_block=1, num_grow_ch=8, scale=4)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "esrgan_test.pth"
            torch.save({"params_ema": model_a.state_dict()}, ckpt)
            load_checkpoint(model_b, ckpt, torch.device("cpu"))

        for p1, p2 in zip(model_a.parameters(), model_b.parameters()):
            self.assertTrue(torch.equal(p1, p2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
