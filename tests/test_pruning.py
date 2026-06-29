import importlib.util
import unittest


@unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch is not installed")
@unittest.skipIf(importlib.util.find_spec("torch_pruning") is None, "torch-pruning is not installed")
class PruningTest(unittest.TestCase):
    def test_structured_pruning_keeps_output_shape(self):
        import torch

        from src.models import build_model
        from src.prune import apply_structured_pruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model({"base_channels": 8}).to(device)
        before_params = sum(p.numel() for p in model.parameters())
        info = apply_structured_pruning(model, (64, 64), ratio=0.25, device=device, round_to=2)
        after_params = sum(p.numel() for p in model.parameters())
        y = model(torch.randn(1, 3, 64, 64, device=device))
        self.assertEqual(tuple(y.shape), (1, 1, 64, 64))
        self.assertLess(after_params, before_params)
        self.assertGreater(info["param_reduction"], 0)


if __name__ == "__main__":
    unittest.main()
