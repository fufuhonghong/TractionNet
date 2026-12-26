"""Data access for the shrunk Schmitt et al. 16 kPa dataset.

On-disk layout (written by mp.convert_raw_frames):
    <root>/<cell>/frame_XXXX.npy   float16 [5, 496, 496] = [F_x, F_y, mask, zyxin, other]
    <root>/cell_mean_baselines.csv, cell_force_baselines_bydataset.csv

Normalisation follows the official repo (utils/data_processing.py):
    zyxin  -> clip((Z - mu_out) / (mu_in - mu_out), 0)          'outside_inside'
    other  -> same with the actin_* columns
    force  -> F / (10 * F_mean_dataset) / 0.25, |F| < 0.4 set to 0  'mean_dataset' + Threshold
Frames are 1 min apart (paper STAR Methods).
"""
import glob
import os

import numpy as np
import pandas as pd

UM_PER_PX = 0.17 * 2          # raw 0.17 um/px, 2x pooled
FORCE_SCALE = 10 * 0.25       # F_norm = F / (F_mean * FORCE_SCALE)
FORCE_THRESHOLD = 0.4

# Y-27632 added at t=30 and washed out at t=75 (min) for these datasets.
ROCK_PREFIXES = ("11_", "17_", "pax_", "myo_")
ROCK_WINDOW = (30, 75)


def list_cells(root):
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def is_rock(cell):
    return cell.startswith(ROCK_PREFIXES)


class Baselines:
    def __init__(self, root, force_csv=None):
        self.prot = pd.read_csv(os.path.join(root, "cell_mean_baselines.csv")).set_index("cell")
        self.force = pd.read_csv(force_csv or os.path.join(root, "cell_force_baselines_bydataset.csv")).set_index("cell")

    def zyxin(self, cell):
        r = self.prot.loc[cell]
        return r.zyxin_lifetime_mean_outside, r.zyxin_lifetime_mean_inside

    def other(self, cell):
        r = self.prot.loc[cell]
        return r.actin_lifetime_mean_outside, r.actin_lifetime_mean_inside

    def f_mean(self, cell):
        return self.force.loc[cell].F_lifetime_mean_avg


def _norm_protein(x, out, inside):
    if not inside > out:  # channel absent (e.g. zyxin-only datasets)
        return np.zeros_like(x)
    x = (x - out) / (inside - out)
    return np.clip(x, 0, None)


def load_cell(root, cell, baselines=None, frames=None, threshold=True):
    """Return dict of float32 arrays for one cell: F [T,2,H,W], mask [T,H,W] bool,
    zyxin [T,H,W], other [T,H,W], t [T] (minutes)."""
    baselines = baselines or Baselines(root)
    files = sorted(glob.glob(os.path.join(root, cell, "frame_*.npy")))
    t = np.array([int(os.path.basename(f)[6:10]) for f in files])
    if frames is not None:
        keep = np.isin(t, frames)
        files, t = [f for f, k in zip(files, keep) if k], t[keep]
    raw = np.stack([np.load(f) for f in files]).astype(np.float32)

    F = raw[:, 0:2] / (baselines.f_mean(cell) * FORCE_SCALE)
    if threshold:
        mag = np.linalg.norm(F, axis=1, keepdims=True)
        F = np.where(mag < FORCE_THRESHOLD, 0.0, F)
    return {
        "cell": cell,
        "t": t,
        "F": F,
        "mask": raw[:, 2] > 0,
        "zyxin": _norm_protein(raw[:, 3], *baselines.zyxin(cell)),
        "other": _norm_protein(raw[:, 4], *baselines.other(cell)),
    }
