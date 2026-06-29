import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


@unittest.skipIf(importlib.util.find_spec("torch") is None, "PyTorch is not installed")
class DatasetTest(unittest.TestCase):
    def test_dataset_shapes(self):
        from src.data.tusimple import TusimpleSegmentationDataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train/images").mkdir(parents=True)
            (root / "train/masks").mkdir(parents=True)
            image = Image.fromarray(np.full((16, 32, 3), 255, dtype=np.uint8))
            mask = Image.fromarray(np.full((16, 32), 255, dtype=np.uint8))
            image.save(root / "train/images/sample.jpg")
            mask.save(root / "train/masks/sample.png")
            with (root / "train.jsonl").open("w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "image": "train/images/sample.jpg",
                            "mask": "train/masks/sample.png",
                            "raw_file": "sample.jpg",
                        }
                    )
                    + "\n"
                )

            dataset = TusimpleSegmentationDataset(root, split="train", image_size=(32, 16), augment=False)
            sample = dataset[0]
            self.assertEqual(tuple(sample["image"].shape), (3, 16, 32))
            self.assertEqual(tuple(sample["mask"].shape), (1, 16, 32))
            self.assertEqual(float(sample["mask"].max()), 1.0)


if __name__ == "__main__":
    unittest.main()
