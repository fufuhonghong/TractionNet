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
    fig = plt.figure(figsize=(12, 4.47), dpi=220, facecolor="white")
    titles = ["Zyxin fluorescence", "Measured traction", "TractionNet prediction"]
    # Use one square crop for all three panels. Scoring uses the full frame.
    yy, xx = np.where(mask)
    n = min(max(int(np.ptp(xx)), int(np.ptp(yy))) + 73, *z.shape)
    x0 = int(np.clip((xx.min() + xx.max() - n) // 2, 0, z.shape[1] - n))
    y0 = int(np.clip((yy.min() + yy.max() - n) // 2, 0, z.shape[0] - n))
    crop = np.s_[y0:y0+n, x0:x0+n]
    z, mask = z[crop], mask[crop]
    measured = tuple(a[crop] for a in measured)
    predicted = tuple(a[crop] for a in predicted)
    for i, title in enumerate(titles):
        ax = fig.add_axes([(0.04 + i*3.77)/12, 0.14/4.47, 3.68/12, 3.68/4.47])
        ax.set_title(title, color="#172331", fontsize=14, fontweight="bold", pad=10)
        ax.set_axis_off()
        if i == 0:
            ax.imshow(np.sqrt(z), cmap="gray", vmin=0, vmax=np.sqrt(np.percentile(z[mask], 99.5)),
                      interpolation="bilinear")
            ax.plot([24, 24 + 20/0.34], [n-28]*2, lw=2.7, c="white", solid_capstyle="butt")
            ax.text(24, n-40, "20 µm", color="white", size=11)
            continue
        fx, fy = measured if i == 1 else predicted
        mag = np.hypot(fx, fy)
        heat = ax.imshow(np.where(mask, mag, 0), cmap="inferno", vmin=0, vmax=4,
                         interpolation="bilinear")
        y, x = np.mgrid[4:n:9, 4:n:9]
        show = mask[y, x] & (mag[y, x] > 0.8)
        x, y = x[show], y[show]
        scale = np.minimum(8, 22/mag[y, x])
        ax.quiver(x, y, fx[y,x]*scale, fy[y,x]*scale, color="white", angles="xy",
                  scale_units="xy", scale=1, width=0.0023, pivot="middle",
                  headwidth=3.5, headlength=4.4, headaxislength=3.8)
        if i == 2:
            ax.text(.965, .96, f"R = {score:.3f}", color="white", fontsize=12,
                    ha="right", va="top", transform=ax.transAxes)
    bar = fig.colorbar(heat, cax=fig.add_axes([.953, .24, .012, .49]), ticks=[0, 2, 4])
    bar.ax.tick_params(length=2.5, labelsize=10)
    bar.ax.set_title("|F|", fontsize=11, pad=7)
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
