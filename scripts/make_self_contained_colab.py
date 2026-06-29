from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "colab_full_project.ipynb"

PROJECT_FILES = [
    "requirements.txt",
    "pyproject.toml",
    "configs/baseline_unet.yaml",
    "configs/colab_unet.yaml",
    "configs/smoke_unet.yaml",
    "scripts/create_smoke_tusimple.py",
    "src/__init__.py",
    "src/config.py",
    "src/engine.py",
    "src/evaluate.py",
    "src/infer_video.py",
    "src/metrics.py",
    "src/postprocess.py",
    "src/prepare_tusimple.py",
    "src/prune.py",
    "src/train.py",
    "src/data/__init__.py",
    "src/data/masks.py",
    "src/data/tusimple.py",
    "src/models/__init__.py",
    "src/models/unet.py",
    "src/utils/__init__.py",
    "src/utils/checkpoint.py",
    "src/utils/model_stats.py",
    "tests/test_dataset.py",
    "tests/test_masks.py",
    "tests/test_model.py",
    "tests/test_prepare_tusimple.py",
    "tests/test_pruning.py",
]


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def writefile_cell(relative_path: str) -> dict:
    path = ROOT / relative_path
    text = path.read_text(encoding="utf-8")
    return code(f"%%writefile {relative_path}\n{text}")


def build_notebook() -> dict:
    cells = [
        markdown(
            "# Real-Time Lane Detection With Structured Pruning\n\n"
            "Bu notebook projenin tamamini kendi icinde tasir. Ayrica proje zip'i yuklemene gerek yok.\n\n"
            "Sadece bu notebook'u Colab'da ac, GPU runtime sec ve `kaggle.json` dosyani yukle."
        ),
        markdown(
            "## 1. GPU kontrolu\n\n"
            "`Runtime > Change runtime type > GPU` secili degilse once onu sec."
        ),
        code("!nvidia-smi\n!python --version"),
        markdown("## 2. Proje klasorunu hazirla"),
        code(
            "from pathlib import Path\n"
            "import os\n\n"
            "PROJECT_ROOT = Path('/content/lane_project')\n"
            "PROJECT_ROOT.mkdir(parents=True, exist_ok=True)\n"
            "os.chdir(PROJECT_ROOT)\n"
            "for folder in ['src/data', 'src/models', 'src/utils', 'configs', 'scripts', 'tests', 'outputs']:\n"
            "    (PROJECT_ROOT / folder).mkdir(parents=True, exist_ok=True)\n"
            "print('Project root:', PROJECT_ROOT)"
        ),
        markdown("## 3. Proje dosyalari\n\nAsagidaki hucreler Python proje dosyalarini Colab icinde olusturur."),
    ]

    for relative_path in PROJECT_FILES:
        cells.append(writefile_cell(relative_path))

    cells.extend(
        [
            markdown("## 4. Paketleri kur"),
            code(
                "!pip -q install kaggle torch-pruning PyYAML tqdm opencv-python pytest pandas\n"
                "import torch, cv2, torch_pruning\n"
                "print('torch:', torch.__version__)\n"
                "print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')\n"
                "print('cv2:', cv2.__version__)\n"
            ),
            markdown(
                "## 5. Kaggle token yukle\n\n"
                "Burada sadece `kaggle.json` veya sende oldugu gibi `kaggle (1).json` dosyasini yukle."
            ),
            code(
                "from google.colab import files\n"
                "uploaded = files.upload()\n"
                "print(uploaded.keys())"
            ),
            code(
                "from pathlib import Path\n"
                "import os\n"
                "import shutil\n\n"
                "content = Path('/content')\n"
                "candidates = list(content.glob('kaggle*.json')) + list(Path.cwd().glob('kaggle*.json'))\n"
                "if not candidates:\n"
                "    raise FileNotFoundError('kaggle.json dosyasini yuklemedin.')\n"
                "kaggle_json = candidates[0]\n"
                "kaggle_dir = Path.home() / '.kaggle'\n"
                "kaggle_dir.mkdir(exist_ok=True)\n"
                "shutil.copy(kaggle_json, kaggle_dir / 'kaggle.json')\n"
                "os.chmod(kaggle_dir / 'kaggle.json', 0o600)\n"
                "print('Kaggle token hazir:', kaggle_dir / 'kaggle.json')"
            ),
            markdown("## 6. Kod testleri"),
            code("!pytest -q"),
            markdown(
                "## 7. TuSimple veri setini Colab'a indir\n\n"
                "Bu indirme bilgisayarina degil Colab runtime'ina yapilir. Runtime kapanirsa veri silinir."
            ),
            code(
                "!mkdir -p /content/tusimple_raw\n"
                "!kaggle datasets download -d manideep1108/tusimple -p /content/tusimple_raw --unzip --force"
            ),
            markdown("## 8. Segmentasyon maskelerini hazirla"),
            code(
                "!python -m src.prepare_tusimple --data-root /content/tusimple_raw --out /content/tusimple_processed --image-size 640 360 --line-width 8\n"
                "from pathlib import Path\n"
                "for split in ['train', 'val']:\n"
                "    manifest = Path('/content/tusimple_processed') / f'{split}.jsonl'\n"
                "    print(split, sum(1 for _ in manifest.open()))\n"
            ),
            markdown(
                "## 9. Baseline U-Net egit\n\n"
                "Final sonuc icin 60 epoch calisir. Deneme yapmak istersen bir sonraki hucreden once "
                "`configs/colab_unet.yaml` icindeki `epochs` degerini dusurebilirsin."
            ),
            code("!python -m src.train --config configs/colab_unet.yaml"),
            markdown("## 10. Baseline degerlendir"),
            code("!python -m src.evaluate --checkpoint /content/runs/baseline/best.pt --split val --fps-steps 100"),
            markdown("## 11. Structured pruning + fine-tuning"),
            code(
                "PRUNE_RATIOS = [0.25, 0.40, 0.50]\n"
                "FINE_TUNE_EPOCHS = 15\n\n"
                "for ratio in PRUNE_RATIOS:\n"
                "    out = f'/content/runs/pruned_{ratio:g}'\n"
                "    !python -m src.prune --checkpoint /content/runs/baseline/best.pt --ratio {ratio} --fine-tune-epochs {FINE_TUNE_EPOCHS} --out-run {out} --fps-steps 100"
            ),
            markdown("## 12. Karsilastirma tablosu"),
            code(
                "import pandas as pd\n"
                "from pathlib import Path\n\n"
                "rows = []\n"
                "for csv_path in sorted(Path('/content/runs').glob('pruned_*/comparison.csv')):\n"
                "    frame = pd.read_csv(csv_path)\n"
                "    frame['run'] = csv_path.parent.name\n"
                "    rows.append(frame)\n"
                "comparison = pd.concat(rows, ignore_index=True)\n"
                "comparison.to_csv('/content/runs/pruning_comparison_all.csv', index=False)\n"
                "comparison"
            ),
            markdown("## 13. Video uzerinde seritleri isaretle"),
            code(
                "from pathlib import Path\n"
                "import json\n\n"
                "data_root = Path('/content/tusimple_raw')\n"
                "label_file = next(data_root.rglob('label_data_0531.json'))\n"
                "with label_file.open() as handle:\n"
                "    record = json.loads(handle.readline())\n"
                "raw = Path(record['raw_file'])\n"
                "candidates = [data_root / raw, label_file.parent / raw, data_root / 'TUSimple' / 'train_set' / raw]\n"
                "image_path = next((p for p in candidates if p.exists()), None)\n"
                "if image_path is None:\n"
                "    matches = list(data_root.rglob(raw.name))\n"
                "    if not matches:\n"
                "        raise FileNotFoundError(record['raw_file'])\n"
                "    image_path = matches[0]\n"
                "clip_dir = image_path.parent\n"
                "print('Demo clip:', clip_dir)"
            ),
            code(
                "!mkdir -p /content/outputs\n"
                "!python -m src.infer_video --checkpoint /content/runs/pruned_0.4/best.pt --input \"{clip_dir}\" --output /content/outputs/colab_demo.mp4\n"
                "from IPython.display import Video\n"
                "Video('/content/outputs/colab_demo.mp4', embed=True)"
            ),
            markdown("## 14. Sonuclari Google Drive'a kaydet"),
            code(
                "from google.colab import drive\n"
                "drive.mount('/content/drive')\n"
                "!mkdir -p /content/drive/MyDrive/lane_detection_pruning_outputs\n"
                "!cp -r /content/runs /content/drive/MyDrive/lane_detection_pruning_outputs/\n"
                "!cp -r /content/outputs /content/drive/MyDrive/lane_detection_pruning_outputs/\n"
                "print('Kaydedildi: MyDrive/lane_detection_pruning_outputs')"
            ),
        ]
    )

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build_notebook(), indent=1), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
