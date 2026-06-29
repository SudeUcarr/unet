import importlib.util
import unittest


@unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch is not installed")
class ModelTest(unittest.TestCase):
    def test_unet_forward_shape(self):
        import torch

        from src.models import build_model

        model = build_model({"base_channels": 8})
        x = torch.randn(2, 3, 64, 128)
        y = model(x)
        self.assertEqual(tuple(y.shape), (2, 1, 64, 128))


if __name__ == "__main__":
    unittest.main()
