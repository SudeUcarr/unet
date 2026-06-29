import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.prepare_tusimple import prepare_split


class PrepareTusimpleTest(unittest.TestCase):
    def test_prepare_split_writes_images_masks_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            out = Path(tmp) / "processed"
            clip_dir = root / "clips/0313-1/60"
            clip_dir.mkdir(parents=True)
            Image.fromarray(np.full((64, 128, 3), 180, dtype=np.uint8)).save(clip_dir / "20.jpg")
            record = {
                "lanes": [[20, -2, 60]],
                "h_samples": [10, 30, 50],
                "raw_file": "clips/0313-1/60/20.jpg",
            }
            with (root / "label_data_0313.json").open("w", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

            summary = prepare_split(
                split="train",
                data_root=root,
                out_root=out,
                image_size=(64, 32),
                line_width=4,
                limit=1,
            )

            self.assertEqual(summary["samples"], 1)
            self.assertTrue((out / "train.jsonl").exists())
            rows = (out / "train.jsonl").read_text(encoding="utf-8").strip().splitlines()
            row = json.loads(rows[0])
            self.assertTrue((out / row["image"]).exists())
            self.assertTrue((out / row["mask"]).exists())


if __name__ == "__main__":
    unittest.main()
