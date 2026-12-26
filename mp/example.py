"""Recreate the README example from the converted MEF data and a released checkpoint."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from mp.data import Baselines, load_cell
from mp.predict import load_model, predict
from mp.seqdata import valid_mask

CELL, TIME = "10_cell_3", 0
RUN = "dino-pre-transformer-T1-k0-f0-s0"


def plot(z, mask, measured, predicted, score, path):
    # Use the same field of view and vector scaling for measurement and prediction.
    yy, xx = np.where(mask)
    pad = 23
    side = min(max(np.ptp(xx), np.ptp(yy)) + 1 + 2*pad, *mask.shape)
    x0 = np.clip((xx.min() + xx.max() + 1 - side)//2, 0, mask.shape[1] - side)
    y0 = np.clip((yy.min() + yy.max() + 1 - side)//2, 0, mask.shape[0] - side)
    crop = np.s_[y0:y0+side, x0:x0+side]
    # Anchor the grid to the cell so expanding the crop preserves arrow positions.
    grid_x = max(0, xx.min() - pad - x0) + 4
    grid_y = max(0, yy.min() - pad - y0) + 4
    z, mask = z[crop], mask[crop]
    h, w = mask.shape
    panel_width = panel_height = 4.4
    gap = .09
    width = 3*panel_width + 2*gap + .65
    height = panel_height + .62
    fig = plt.figure(figsize=(width, height), dpi=210, facecolor="white")
    titles = ["Zyxin fluorescence", "Measured traction", "TractionNet prediction"]
    for i, title in enumerate(titles):
        ax = fig.add_axes([(.02+i*(panel_width+gap))/width, .05/height,
                           panel_width/width, panel_height/height])
        ax.set_title(title, color="#172331", fontsize=15, fontweight="bold", pad=10)
        ax.set_axis_off()
        if i == 0:
            ax.imshow(np.sqrt(z), cmap="gray", vmin=0, vmax=np.sqrt(np.percentile(z[mask], 99.5)),
                      interpolation="bilinear")
            ax.plot([16, 16+20/0.34], [h-18]*2, lw=2.6, c="white", solid_capstyle="butt")
            ax.text(16, h-28, "20 µm", color="white", size=12)
            continue
        fx, fy = (a[crop] for a in (measured if i==1 else predicted))
        mag = np.hypot(fx, fy)
        heat = ax.imshow(np.where(mask, mag, 0), cmap="inferno", vmin=0, vmax=4,
                         interpolation="bilinear")
        y, x = np.mgrid[grid_y:h:8, grid_x:w-4:8]
        x[1::2] += 4
        show = mask[y, x] & (mag[y, x] > .8)
        x, y = x[show], y[show]
        m = mag[y, x]
        scale = np.minimum(18*m, 40)/m
        ax.quiver(x, y, fx[y,x]*scale, fy[y,x]*scale, color="white", angles="xy",
                  scale_units="xy", scale=1, width=.004, pivot="middle",
                  headwidth=3.7, headlength=5, headaxislength=4.3,
                  edgecolor=(.04, .01, .09, .8), linewidth=.36)
        if i == 2:
            ax.text(.965, .94, f"R = {score:.3f}", color="white", fontsize=13,
                    ha="right", va="top", transform=ax.transAxes)
    bar = fig.colorbar(heat, cax=fig.add_axes([(width-.49)/width, .155, .012, .56]), ticks=[0, 2, 4])
    bar.ax.tick_params(length=2.5, labelsize=11)
    bar.ax.set_title("|F|", fontsize=12, pad=7)
    bar.outline.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/All_16kpa"))
    parser.add_argument("--out", type=Path, default=Path("results/example"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    row = pd.read_csv(args.data / "cell_mean_baselines.csv").set_index("cell").loc[CELL]
    frame = np.load(args.data / CELL / f"frame_{TIME:04d}.npy", allow_pickle=False)
    outside = float(row.zyxin_lifetime_mean_outside)
    inside = float(row.zyxin_lifetime_mean_inside)
    if inside <= outside:
        raise ValueError("Check the fluorescence baseline")
    z = np.maximum((frame[3].astype("float32") - outside) / (inside - outside), 0)
    z = z.astype("float16").astype("float32")
    model = load_model(Path("checkpoints") / RUN, args.device,
                       Path("weights/dinov2_repo"), Path("weights/dinov2_vitb14_pretrain.pth"))
    output = predict(model, z, args.device)
    np.save(args.out / "input.npy", z)
    np.savez_compressed(args.out / "prediction.npz", **output)

    # The reference field is used only for scoring and display.
    ref = load_cell(args.data, CELL, Baselines(args.data, "splits/force_baselines_fold0.csv"),
                    frames=[TIME])
    mask, field = ref["mask"][0], ref["F"][0]
    valid = valid_mask(mask)
    score = np.corrcoef(np.hypot(*field)[valid], output["magnitude"][valid])[0, 1]
    plot(z, mask, field, (output["Fx"], output["Fy"]), score, args.out / "example.png")
    print(f"{CELL}, t = {TIME} min, Pearson R = {score:.4f} ({valid.sum()} valid pixels)")


if __name__ == "__main__":
    main()
