# PolypGuard

## Project structure

- `src/models/` — Swin global model, ZoomNeXt local model and combined architecture
- `src/utils/` — region selection, metrics and reproducibility helpers
- `src/dataset.py` — deterministic, stratified 70/15/15 dataloaders from class folders
- `train.py` — two-stage training entry point

## Environment

Python 3.10 is recommended.

```powershell
py -3.10 -m pip install -r requirements.txt
```

## Training

Place the remaining labeled images in two class folders (the total may be less than 2,000 after duplicate removal):

```text
data/Hyper-Kvasir/polyp/
data/Hyper-Kvasir/non-polyp/
```

Run:

```powershell
py -3.10 train.py --hyper-kvasir data/Hyper-Kvasir --checkpoint-dir checkpoints
```

Training creates a deterministic, stratified 70/15/15 split in code using seed 42 by default; split sizes are based on the number of images actually present, and evaluation recreates the same split with the same seed. Both class folders must contain enough images for stratification. It uses inverse-frequency weighted cross-entropy and selects the best global and full-model checkpoints by validation F1. To skip the global stage, pass `--resume-global` only when the saved Swin checkpoint was trained on the same source images and seed.

The implementation uses:

- 512×512 images
- 384×384 local regions
- two selected regions
- batch size 16
- AdamW learning rate 1e-4
- 10 epochs
- cosine annealing
- dynamic threshold mean + 1.25 standard deviations



## CPU/GPU efficiency benchmark

```powershell
py -3.10 benchmark.py --runs 50 --checkpoint checkpoints/Zoom_DECAM_local_finetuned.pth
```
