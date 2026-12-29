# TractionNet

Predict a two-dimensional cellular traction field from a fluorescence image.

**Paper**

Lou, H. & Yan, J. [TractionNet: Pretrained Visual Representations for Cellular Traction Force Inference](https://www.biorxiv.org/content/10.64898/2026.12.23.776589v1). *bioRxiv* (2026).<br>
DOI: 10.64898/2026.12.23.776589

[PDF](https://www.biorxiv.org/content/10.64898/2026.12.23.776589v1.full.pdf) · [BibTeX](#citation)

[Try the example](#example-prediction) · [Install](#1-install) · [Run inference](#4-run-inference) · [Read the output](#5-read-the-prediction)

## Architecture

![TractionNet architecture. Frozen DINOv2 features enter three skip connections through a shared projection, a Transformer and multiscale adapters.](docs/assets/architecture.png)

## Example prediction

![Zyxin fluorescence, measured traction and a TractionNet prediction for the same held-out fibroblast.](docs/assets/example.png)

**MEF `10_cell_3` at 0 min** · Fold 0, seed 0. Both maps use the same normalized magnitude scale. White arrows show traction direction.

This example includes the [Zyxin frame](examples/10_cell_3_t0000.npy), [cell mask](examples/10_cell_3_t0000_mask.npy) and [measured traction (ground truth)](examples/10_cell_3_t0000_gt.npz) from [Schmitt et al.](docs/DATA.md#prepare-the-mef-dataset). After [installation](#1-install) and [weight setup](#2-set-up-the-weights), run this from the repository root. No dataset download is needed.

```bash
python -m mp.example
```

Open `results/example/example.png` to compare the fluorescence input, measured traction and prediction. The command prints Pearson R (about 0.886) and saves the full 496 × 496 predictions in `results/example/prediction.npz`. Both heatmaps are masked outside the cell, with complete arrows at the boundary.

The model uses only the normalized fluorescence frame. The script loads the mask and ground truth after inference for scoring and plotting. The bundled `Fx` and `Fy` use the fold 0 normalization, with both components set to zero where normalized magnitude is below 0.4.

## 1. Install

Run the commands from the TractionNet directory. Use Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Set up the weights

Download [tractionnet-checkpoints-v1.0.0.zip](https://github.com/fufuhonghong/TractionNet/releases/download/v1.0.4/tractionnet-checkpoints-v1.0.0.zip) into the repository root. Extract the checkpoints and set up the [DINOv2](https://github.com/facebookresearch/dinov2) encoder.

```bash
unzip -n tractionnet-checkpoints-v1.0.0.zip
mkdir -p weights
git clone https://github.com/facebookresearch/dinov2.git weights/dinov2_repo
git -C weights/dinov2_repo checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth \
  -o weights/dinov2_vitb14_pretrain.pth
```

## 3. Prepare the input

Use a single normalized fluorescence image saved as a 2D NumPy array. If you already have `input.npy`, skip to step 4.

For a raw fluorescence array, use the mean intensities inside and outside the cell measured over the image sequence. Replace the two example values below with your own.

```python
import numpy as np

image = np.load("fluorescence.npy").astype("float32")
inside, outside = 80.0, 10.0  # example values only
if inside <= outside:
    raise ValueError("Check the fluorescence channel and background")
z = np.maximum((image - outside) / (inside - outside), 0)
np.save("input.npy", z)
```

Use images sampled at 0.34 µm per pixel when possible. No traction measurements are required for prediction.

## 4. Run inference

```bash
python -m mp.predict input.npy prediction.npz \
  --run checkpoints/dino-pre-transformer-T1-k0-f0-s0
```

The command uses CUDA when available and otherwise runs on CPU. Add `--device cpu` to force CPU inference. Choose a new output filename for each run.

The suffix `f0-s0` selects fold 0 and seed 0. Both indices range from 0 to 2. For a held-out MEF example, use the fold listed in [cell_folds.csv](splits/cell_folds.csv).

## 5. Read the prediction

```python
import numpy as np
import matplotlib.pyplot as plt

with np.load("prediction.npz") as field:
    fx, fy = field["Fx"], field["Fy"]
    plt.imshow(np.hypot(fx, fy), cmap="inferno")
    plt.colorbar(label="Normalized traction magnitude")
    plt.show()
```

The output contains `Fx` (columns), `Fy` (rows), `magnitude` (raw model output) and `angle` (radians). Each array has the input image dimensions. Force values are in normalized units, not kPa.

For retraining, follow the [data preparation and training commands](docs/DATA.md).

## Citation

If you use TractionNet or its pretrained weights in your research, please cite our [bioRxiv preprint](https://www.biorxiv.org/content/10.64898/2026.12.23.776589v1).

```bibtex
@article{lou2026tractionnet,
  author  = {Lou, Hongfu and Yan, Jie},
  title   = {{TractionNet}: Pretrained Visual Representations for Cellular Traction Force Inference},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.23.776589},
  url     = {https://www.biorxiv.org/content/10.64898/2026.12.23.776589v1}
}
```
