"""Predict the bundled MEF frame and compare it with the measured traction."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mp.data import Baselines, load_cell
from mp.predict import load_model, predict
from mp.seqdata import valid_mask

CELL, TIME = "10_cell_3", 0
RUN = "dino-pre-transformer-T1-k0-f0-s0"
INPUT = Path(__file__).resolve().parents[1] / "examples" / "10_cell_3_t0000.npy"
MASK = INPUT.with_name("10_cell_3_t0000_mask.npy")
GT = INPUT.with_name("10_cell_3_t0000_gt.npz")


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
    titles = ["Zyxin fluorescence", "Measured traction", "TractionNet prediction"]
    width = len(titles)*panel_width + (len(titles)-1)*gap + .65
    height = panel_height + .62
    fig = plt.figure(figsize=(width, height), dpi=210, facecolor="white")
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
        is_prediction = i == len(titles)-1
        fx, fy = (a[crop] for a in (predicted if is_prediction else measured))
        mag = np.hypot(fx, fy)
        heat = ax.imshow(np.where(mask, mag, 0), cmap="inferno", vmin=0, vmax=4,
                         interpolation="bilinear")
        # Sample inside the cell and draw complete arrows over the masked heatmap.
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
        if is_prediction:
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
    parser.add_argument("--data", type=Path, help="Read the reference from converted MEF data instead of the bundled files")
    parser.add_argument("--out", type=Path, default=Path("results/example"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    z = np.load(INPUT, allow_pickle=False)
    run = Path("checkpoints") / RUN
    repo = Path("weights/dinov2_repo")
    weights = Path("weights/dinov2_vitb14_pretrain.pth")
    for required in (run / "config.json", run / "model_state.pt", repo / "hubconf.py", weights):
        if not required.is_file():
            parser.error(f"Missing {required}. Complete step 2 in the README first.")
    model = load_model(run, args.device, repo, weights)
    output = predict(model, z, args.device)
    np.save(args.out / "input.npy", z)
    np.savez_compressed(args.out / "prediction.npz", **output)

    # Only read the reference and mask after inference, for scoring and display.
    if args.data is None:
        mask = np.load(MASK, allow_pickle=False)
        with np.load(GT, allow_pickle=False) as gt:
            field = np.stack([gt["Fx"], gt["Fy"]])
    else:
        ref = load_cell(args.data, CELL, Baselines(args.data, "splits/force_baselines_fold0.csv"),
                        frames=[TIME])
        mask, field = ref["mask"][0], ref["F"][0]
    if mask.shape != z.shape or mask.dtype != np.bool_ or not mask.any():
        parser.error("Expected a nonempty boolean cell mask matching the example frame")
    if field.shape != (2, *z.shape) or not np.isfinite(field).all():
        parser.error("Expected two finite measured traction components matching the example frame")
    valid = valid_mask(mask)
    score = np.corrcoef(np.hypot(*field)[valid], output["magnitude"][valid])[0, 1]
    print(f"{CELL}, t = {TIME} min, Pearson R = {score:.4f} ({valid.sum()} valid pixels)")
    plot(z, mask, field, (output["Fx"], output["Fy"]), score, args.out / "example.png")
    print(f"Saved {args.out / 'example.png'} and {args.out / 'prediction.npz'}")


if __name__ == "__main__":
    main()
