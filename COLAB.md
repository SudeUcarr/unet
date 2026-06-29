# Colab Workflow

Use this workflow when you do not want to download the full TuSimple dataset to
your own computer. The dataset will be downloaded inside the Colab runtime.

## Recommended: Single Notebook

Open this file directly in Google Colab:

- `notebooks/colab_full_project.ipynb`

This notebook contains the whole project. You only upload your Kaggle API file
when the notebook asks:

- your Kaggle API file, `kaggle.json`

## Colab Runtime

In Colab, choose:

- `Runtime > Change runtime type`
- Hardware accelerator: `T4 GPU` or another GPU

The notebook installs dependencies, configures Kaggle credentials, downloads
TuSimple to `/content/tusimple_raw`, prepares masks, trains the U-Net baseline,
evaluates it, prunes it, and exports a demo video.

## Alternative: Zip-Based Notebook

The older zip-based workflow is still available in
`notebooks/colab_tusimple_lane_pruning.ipynb`, but the recommended notebook is
`notebooks/colab_full_project.ipynb` because all project code is visible as
Colab cells.

## Outputs

The important Colab outputs are:

- `/content/runs/baseline/best.pt`
- `/content/runs/pruned_0.25/best.pt`
- `/content/runs/pruned_0.4/best.pt`
- `/content/runs/pruned_0.5/best.pt`
- `/content/outputs/colab_demo.mp4`

At the end of the notebook, mount Google Drive and copy `/content/runs` plus
`/content/outputs` to Drive so they survive after the runtime shuts down.
