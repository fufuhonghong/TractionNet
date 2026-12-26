"""Train TractionNet and evaluate the final epoch on the held-out fold."""
import argparse
import json
import math
import os
import sys
import time

START = time.time()

import numpy as np
import pandas as pd
import torch

from mp.data import list_cells
from mp.models import TractionNet, am_loss, n_params, wrap
from mp.seqdata import CellStore, FrameDataset, seed_worker

DATASET_PREFIXES = ["08_", "10_", "11_", "17_", "pax_", "myo_"]


def folds(cells, n_folds, seed=0):
    """Stratified by dataset (imaging day) so each fold sees every day."""
    rng = np.random.default_rng(seed)
    fold = {}
    for p in DATASET_PREFIXES:
        group = [c for c in cells if c.startswith(p)]
        rng.shuffle(group)
        offset = rng.integers(n_folds)
        for i, c in enumerate(group):
            fold[c] = (i + offset) % n_folds
    return fold

def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    rows = []
    for b in loader:
        pred = model(b["x"].to(device)).cpu()
        y, m = b["y"], b["mask"]
        for n in range(len(y)):
            p, t, mk = pred[n], y[n], m[n]
            loss, mag_mse, ang_mse = am_loss(p[None], t[None], mk[None])
            pm, tm = p[0][mk].numpy(), t[0][mk].numpy()
            nz = mk & (t[0] > 0)
            ang = wrap(t[1][nz] - p[1][nz]).abs().mean().item() * 180 / math.pi if nz.any() else np.nan
            pv = torch.stack([p[0] * torch.cos(p[1]), p[0] * torch.sin(p[1])])[:, mk].numpy().ravel()
            tv = torch.stack([t[0] * torch.cos(t[1]), t[0] * torch.sin(t[1])])[:, mk].numpy().ravel()
            rows.append({"cell": b["cell"][n], "t": int(b["t"][n]), "loss": loss.item(),
                         "mag_mse": mag_mse.item(), "ang_mse": ang_mse.item(),
                         "R_mag": pearson(pm, tm), "R_vec": pearson(pv, tv), "ang_err_deg": ang,
                         "sumF_pred": float(pm.sum()), "sumF_true": float(tm.sum())})
    model.train()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dino-repo", default="weights/dinov2_repo")
    ap.add_argument("--dino-weights", default="weights/dinov2_vitb14_pretrain.pth")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fold", type=int, choices=(0,1,2), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--samples-per-epoch", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--qc", required=True, help="qc_frames.csv from mp.qc; flagged frames are not targets")
    ap.add_argument("--border", type=int, default=24, help="image-edge band excluded from loss/metrics")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop after the epoch that would cross this wall-clock budget (incl. data "
                         "loading), save ckpt.pt and exit; rerunning the same command resumes")
    ap.add_argument("--force-baseline-csv", default=None,
                    help="optional fold-specific force baseline CSV; computed from training cells only")
    a = ap.parse_args()
    if not a.force_baseline_csv:
        a.force_baseline_csv = os.path.join(os.path.dirname(__file__), "..", "splits",
                                            f"force_baselines_fold{a.fold}.csv")
    name = f"dino-pre-transformer-T1-k0-f{a.fold}-s{a.seed}"
    out = os.path.join(a.out, name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "metrics_frames.csv")):
        print(f"[{name}] already finished; nothing to do", flush=True)
        return
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"), indent=1)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cells = list_cells(a.root)
    split_file = os.path.join(os.path.dirname(__file__), "..", "splits", "cell_folds.csv")
    fmap = pd.read_csv(split_file).set_index("cell")["fold"].to_dict()
    if set(cells) - set(fmap):
        ap.error("Unrecognized cells. Check splits/cell_folds.csv and the input directory.")
    test_cells = [c for c in cells if fmap[c] == a.fold]
    train_cells = [c for c in cells if fmap[c] != a.fold]
    if not train_cells or not test_cells or a.samples_per_epoch < a.batch:
        ap.error("Need nonempty train and test sets and at least one full batch")
    print(f"[{name}] train {len(train_cells)} cells, test {len(test_cells)}: {test_cells}", flush=True)

    t0 = time.time()
    store = CellStore(a.root, cells, qc_csv=a.qc, border=a.border, force_csv=a.force_baseline_csv)
    print(f"loaded data in {time.time() - t0:.0f}s", flush=True)

    train_ds = FrameDataset(store, train_cells, train=True, seed=a.seed,
                             samples_per_epoch=a.samples_per_epoch)
    test_ds = FrameDataset(store, test_cells, train=False)
    train_dl = torch.utils.data.DataLoader(train_ds, a.batch, num_workers=a.workers,
                                           drop_last=True, worker_init_fn=seed_worker)
    test_dl = torch.utils.data.DataLoader(test_ds, 2, num_workers=min(a.workers, 2))
    model = TractionNet(a.dino_repo, a.dino_weights).to(device)
    print(f"Trainable parameters: {n_params(model)}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    # paper: gamma 0.99/epoch over 300 epochs -> same total decay over our epochs
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.99 ** (300 / a.epochs))

    log, start_ep = [], 0
    ckpt_path = os.path.join(out, "ckpt.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all([r.cpu() for r in ck["rng_cuda"]])
        log, start_ep = ck["log"], ck["epoch"] + 1
        print(f"resumed from epoch {ck['epoch']} (lr {sched.get_last_lr()[0]:.2e})", flush=True)

    for ep in range(start_ep, a.epochs):
        t_ep = time.time()
        tl, n = 0.0, 0
        for b in train_dl:
            y, mk = b["y"].to(device), b["mask"].to(device)
            pred = model(b["x"].to(device))
            loss, _, _ = am_loss(pred, y, mk)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item()
            n += 1
        sched.step()
        row = {"epoch": ep, "train_loss": tl / n, "time_min": (time.time() - START) / 60}
        if (ep + 1) % a.eval_every == 0 and ep + 1 < a.epochs:
            ev = evaluate(model, test_dl, device)
            row.update(val_loss=float(ev.loss.mean()), val_R_mag=float(ev.R_mag.mean()))
        log.append(row)
        print(row, flush=True)
        pd.DataFrame(log).to_csv(os.path.join(out, "train_log.csv"), index=False)
        torch.save({"model": model.trainable_state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "log": log, "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
                   ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        used = (time.time() - START) / 60
        if a.max_minutes and ep + 1 < a.epochs and used + 1.3 * (time.time() - t_ep) / 60 > a.max_minutes:
            print(f"TIME BUDGET: {used:.1f} min used, stopping after epoch {ep}; rerun to resume", flush=True)
            sys.exit(0)

    # Keep the final epoch, matching the original training protocol.
    torch.save(model.trainable_state_dict(), os.path.join(out, "model_state.pt"))
    ev = evaluate(model, test_dl, device)
    ev.to_csv(os.path.join(out, "metrics_frames.csv"), index=False)
    per_cell = ev.groupby("cell")[["loss", "R_mag", "R_vec", "ang_err_deg"]].mean()
    print(per_cell.to_string(), flush=True)
    print("MEAN over cells:", per_cell.mean().to_dict(), flush=True)


if __name__ == "__main__":
    main()
