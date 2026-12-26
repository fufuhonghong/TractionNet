"""Data quality control: FTTC border artefact width and bad frames.

Outputs in <out>:
  border_profile.csv  mean |F| outside the dilated cell mask vs distance to the image edge
  qc_frames.csv       per frame: mask area, total |F| and zyxin in mask, max |F|, flags
  fig_qc.png

A frame is flagged when its mask area, total in-mask force or total in-mask zyxin
differs from the running median of its neighbours (+-5 frames) by more than REL
(20%). 99% of frames stay within ~25%; a MAD-based z-score flagged 1 frame in 6
because these series are very smooth, and it also caught the real drug wash-in/out.

Usage: python -m mp.qc <data_root> <out_dir>
       python -m mp.qc --reflag <qc_frames.csv>   (re-apply the rule to an existing table)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, distance_transform_edt, median_filter

from mp.data import Baselines, list_cells, load_cell

REL = 0.2
DIL = 10


def flag(df):
    """Add rel_* columns and the 'bad' flag to one cell's per-frame table (sorted by t)."""
    df = df.sort_values("t").copy()
    for col in ("area", "totF", "totZ"):
        x = df[col].values
        df[f"rel_{col}"] = x / median_filter(x, size=11, mode="nearest") - 1
    df["bad"] = (df[["rel_area", "rel_totF", "rel_totZ"]].abs() > REL).any(axis=1)
    return df


if sys.argv[1] == "--reflag":
    q = pd.read_csv(sys.argv[2])
    q = q.drop(columns=[c for c in q.columns if c.startswith(("z_", "rel_")) or c == "bad"])
    q = pd.concat([flag(g) for _, g in q.groupby("cell")], ignore_index=True)
    q.to_csv(sys.argv[2], index=False)
    print(f"flagged {int(q.bad.sum())} / {len(q)}:", q[q.bad].groupby("cell").size().to_dict())
    sys.exit()

root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
bl = Baselines(root)
cells = list_cells(root)

H = W = 496
edge = np.ones((H, W), bool)
edge[1:-1, 1:-1] = False
dist = distance_transform_edt(~edge)  # 0 at the outermost pixel ring
max_d = 60
prof_sum = np.zeros(max_d)
prof_cnt = np.zeros(max_d)

rows = []
for c in cells:
    d = load_cell(root, c, bl)
    F = np.linalg.norm(d["F"], axis=1)
    m = d["mask"]
    for i in range(len(d["t"])):
        outside = ~binary_dilation(m[i], iterations=3 * DIL)  # well away from this cell
        di = dist[outside].astype(int)
        sel = di < max_d
        np.add.at(prof_sum, di[sel], F[i][outside][sel])
        np.add.at(prof_cnt, di[sel], 1)
    area = m.sum((1, 2)).astype(float)
    totF = (F * m).sum((1, 2))
    totZ = (d["zyxin"] * m).sum((1, 2))
    df = flag(pd.DataFrame({"cell": c, "t": d["t"], "area": area, "totF": totF, "totZ": totZ,
                            "maxF_in_mask": (F * m).max((1, 2))}))
    rows.append(df)
    print(f"{c}: {int(df.bad.sum())} flagged of {len(df)}", flush=True)

qc = pd.concat(rows, ignore_index=True)
qc.to_csv(os.path.join(out, "qc_frames.csv"), index=False)
prof = pd.DataFrame({"dist_px": np.arange(max_d), "mean_F_outside_cell": prof_sum / np.maximum(prof_cnt, 1)})
prof.to_csv(os.path.join(out, "border_profile.csv"), index=False)

far = prof.mean_F_outside_cell[40:].mean()
width = int(np.argmax(prof.mean_F_outside_cell.values < 1.5 * far))
print("\nborder profile (mean |F| outside cell, by distance to image edge in pooled px):")
print(prof.iloc[::2].round(4).to_string(index=False))
print(f"\nbackground level (d>=40): {far:.4f}; artefact falls below 1.5x background at d={width} px")
print(f"flagged frames: {int(qc.bad.sum())} / {len(qc)}")
print(qc[qc.bad].groupby("cell").t.apply(list).to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5), dpi=120)
ax[0].plot(prof.dist_px, prof.mean_F_outside_cell)
ax[0].axhline(far, ls="--", c="k")
ax[0].axvline(width, ls=":", c="C3")
ax[0].set_yscale("log")
ax[0].set_xlabel("distance to image edge (pooled px)")
ax[0].set_ylabel("mean |F| outside cell")
for c in cells:
    q = qc[qc.cell == c]
    ax[1].plot(q.t, q.totF / q.totF.median(), lw=0.7)
    b = q[q.bad]
    ax[1].plot(b.t, b.totF / q.totF.median(), "kx", ms=4)
ax[1].set_xlabel("time (min)")
ax[1].set_ylabel("total |F| / median (x = flagged)")
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_qc.png"))
