from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class TusimpleSegmentationDataset:
    """Dataset for processed TuSimple image/mask pairs.

    Each manifest line must include `image`, `mask`, and `raw_file`. Paths may be
    absolute or relative to the processed root.
    """

    def __init__(
        self,
        processed_root: str | Path,
        split: str = "train",
        image_size: tuple[int, int] | None = None,
        augment: bool = False,
        augment_strength: str = "basic",
    ) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "PyTorch is required for TusimpleSegmentationDataset. Install "
                "dependencies with `python -m pip install -r requirements.txt`."
            ) from exc

        self.processed_root = Path(processed_root)
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.augment_strength = augment_strength
        manifest = self.processed_root / f"{split}.jsonl"
        if not manifest.exists():
            raise FileNotFoundError(
                f"Missing manifest: {manifest}. Run `python -m src.prepare_tusimple` first."
            )
        self.samples = self._read_manifest(manifest)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import torch

        sample = self.samples[index]
        image_path = self._resolve(sample["image"])
        mask_path = self._resolve(sample["mask"])

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.image_size is not None:
            image = image.resize(self.image_size, Image.BILINEAR)
            mask = mask.resize(self.image_size, Image.NEAREST)

        if self.augment and self.split == "train":
            image, mask = self._augment(image, mask, self.augment_strength)

        image_arr = np.asarray(image, dtype=np.float32) / 255.0
        image_arr = (image_arr - IMAGENET_MEAN) / IMAGENET_STD
        image_arr = np.transpose(image_arr, (2, 0, 1))
        mask_arr = (np.asarray(mask, dtype=np.float32) > 127).astype(np.float32)[None, ...]

        return {
            "image": torch.from_numpy(image_arr),
            "mask": torch.from_numpy(mask_arr),
            "raw_file": sample.get("raw_file", ""),
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        }

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return self.processed_root / path

    @staticmethod
    def _read_manifest(path: Path) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        if not samples:
            raise ValueError(f"Manifest has no samples: {path}")
        return samples

    @classmethod
    def _augment(
        cls,
        image: Image.Image,
        mask: Image.Image,
        strength: str = "basic",
    ) -> tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.35:
            factor = random.uniform(0.75, 1.25)
            image = ImageEnhance.Brightness(image).enhance(factor)
        if random.random() < 0.35:
            factor = random.uniform(0.8, 1.2)
            image = ImageEnhance.Contrast(image).enhance(factor)
        if strength == "strong":
            image = cls._strong_photometric_augment(image)
        return image, mask

    @staticmethod
    def _strong_photometric_augment(image: Image.Image) -> Image.Image:
        if random.random() < 0.35:
            gamma = random.uniform(0.7, 1.45)
            table = [int(((i / 255.0) ** gamma) * 255.0) for i in range(256)]
            image = image.point(table * 3)
        if random.random() < 0.25:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 1.2)))
        if random.random() < 0.35:
            image = add_random_shadow(image)
        if random.random() < 0.2:
            image = add_sensor_noise(image)
        return image


def add_random_shadow(image: Image.Image) -> Image.Image:
    width, height = image.size
    overlay = Image.new("L", image.size, 0)
    shadow = Image.new("RGB", image.size, (0, 0, 0))
    polygon = [
        (random.randint(0, width), 0),
        (random.randint(0, width), 0),
        (random.randint(0, width), height),
        (random.randint(0, width), height),
    ]
    from PIL import ImageDraw

    draw = ImageDraw.Draw(overlay)
    draw.polygon(polygon, fill=random.randint(45, 95))
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=random.uniform(12, 28)))
    return Image.composite(shadow, image, overlay)


def add_sensor_noise(image: Image.Image) -> Image.Image:
    arr = np.asarray(image, dtype=np.int16)
    noise = np.random.normal(loc=0.0, scale=random.uniform(3.0, 9.0), size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")
