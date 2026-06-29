# Real-Time Lane Detection With Structured Pruning

TuSimple lane detection project with a segmentation baseline, structured pruning, and
video overlay inference.

The repo is organized around five commands:

```powershell
python -m src.prepare_tusimple --data-root data/raw/tusimple --out data/processed/tusimple
python -m src.train --config configs/baseline_unet.yaml
python -m src.evaluate --checkpoint runs/baseline/best.pt --split val
python -m src.prune --checkpoint runs/baseline/best.pt --ratio 0.4 --fine-tune-epochs 15
python -m src.infer_video --checkpoint runs/pruned_0.4/best.pt --input path/to/video_or_clip --output outputs/demo.mp4
```

## Setup

Create a virtual environment, then install dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

On this machine, `python` is not currently on `PATH`; Codex used the bundled
Python executable below:

```powershell
& 'C:\Users\sudeu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m pip install -r requirements.txt
```

For GPU training on the RTX 4060 Laptop GPU, the CPU PyTorch wheel is not enough.
Install the official CUDA wheel after the base requirements:

```powershell
& 'C:\Users\sudeu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m pip install --force-reinstall torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
```

Verify CUDA:

```powershell
& 'C:\Users\sudeu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Dataset

Download the Kaggle TuSimple dataset into:

```text
data/raw/tusimple
```

The preparer expects the original TuSimple structure with `clips/` and label
files such as `label_data_0313.json`, `label_data_0531.json`, and
`label_data_0601.json`. It writes resized images, binary masks, JSONL manifests,
and metadata to `data/processed/tusimple`.

Default split:

- Train: `label_data_0313.json` and `label_data_0601.json`
- Validation: `label_data_0531.json`

## Google Colab

If local Kaggle download is too slow, use the Colab workflow instead. Open
`notebooks/colab_full_project.ipynb` in Colab. This notebook contains the whole
project as cells, so you only upload `kaggle.json` when prompted.

See [COLAB.md](COLAB.md) for the full workflow.

## Outputs

Training and pruning runs write:

- `best.pt` and `last.pt` checkpoints
- `metrics.json`
- `comparison.csv` after pruning
- `outputs/demo.mp4` from video inference

## Smoke Test

Before downloading the full TuSimple dataset, you can run a tiny synthetic
end-to-end check:

```powershell
& 'C:\Users\sudeu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts/create_smoke_tusimple.py
& 'C:\Users\sudeu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m src.prepare_tusimple --data-root data/raw/smoke_tusimple --out data/processed/smoke_tusimple --image-size 96 54 --line-width 3
& 'C:\Users\sudeu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m src.train --config configs/smoke_unet.yaml
& 'C:\Users\sudeu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m src.evaluate --checkpoint runs/smoke/best.pt --split val --fps-steps 5
& 'C:\Users\sudeu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m src.prune --checkpoint runs/smoke/best.pt --ratio 0.25 --fine-tune-epochs 1 --out-run runs/smoke_pruned --fps-steps 5 --round-to 2
& 'C:\Users\sudeu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -m src.infer_video --checkpoint runs/smoke_pruned/best.pt --input data/raw/smoke_tusimple/clips/val --output outputs/smoke_demo.mp4
```

## Notes

- Baseline input size is `640x360` to fit an 8 GB laptop GPU comfortably.
- The baseline is a lightweight U-Net producing a binary lane mask.
- The improved baseline config uses stronger photometric augmentation, dropout,
  higher weight decay, validation threshold tuning, ReduceLROnPlateau, and early
  stopping.
- Training logs include both `val_iou` at the default threshold and
  `monitor_iou`, which is the best validation IoU after threshold tuning.
- Structured pruning uses Torch-Pruning DepGraph when available. Pruned
  checkpoints store the full model object because channel counts change.
