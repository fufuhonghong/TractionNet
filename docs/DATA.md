# Training TractionNet

Run the installation and encoder setup in the [README](../README.md). Training from scratch does not require the TractionNet checkpoint ZIP.

## Prepare the MEF dataset

Download the processed `TractionData_All_16kpa` folder from the [Schmitt et al. archive](https://uchicago.box.com/s/663yzjrxh41antctsyu2i872artqrmtd). Keep the baseline CSV files and all cell directories. Run from the repository root.

```bash
python -m mp.convert_raw_frames /path/to/TractionData_All_16kpa data/All_16kpa
python -m mp.qc data/All_16kpa results/qc
```

The converted files are named `data/All_16kpa/<cell>/frame_XXXX.npy`. Each contains five channels in order: Fx, Fy, mask, fluorescence and the additional protein channel. To use a converted frame with `mp.predict`, take channel 3 and normalize it with the corresponding row in `cell_mean_baselines.csv`.

## Train one run

```bash
python -m mp.train --root data/All_16kpa --out results/training \
  --qc results/qc/qc_frames.csv --fold 0 --seed 0
```

The command uses the cell IDs in `splits/cell_folds.csv` and the corresponding `splits/force_baselines_fold0.csv`. Repeat for each required fold and seed. Use `--workers 0` on machines without multiprocessing support. The loader keeps the dataset in host memory.

To regenerate the fold scales from the complete converted dataset, run the following and pass the relevant file to training with `--force-baseline-csv`.

```bash
python -m mp.make_fold_force_baselines --root data/All_16kpa --out results/scales
```

## Use the trained model

Each run writes `model_state.pt`, `config.json`, `train_log.csv` and `metrics_frames.csv`. To predict with your own weights, pass the run directory to `--run`.

```bash
python -m mp.predict input.npy my_prediction.npz \
  --run results/training/dino-pre-transformer-T1-k0-f0-s0
```

Reusing an unfinished output directory resumes from `ckpt.pt`. Choose a new output directory to start over.
