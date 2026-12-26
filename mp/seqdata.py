"""Single-frame TractionNet data. Fx runs along columns, Fy along rows."""
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_dilation
from torch.utils.data import Dataset

from mp.data import Baselines, load_cell

CROP = 256          # pooled px (~87 um); paper: crops > ~25 um are enough
PAD_MULT = 64       # encoder downsamples by 4**3
DILATE = 10         # pooled px (~3.4 um): TFM forces spill just outside the cell mask
BORDER = 24         # pooled px dropped at the image edge (FTTC artefact; set from mp.qc)


def to_angmag(F):
    """[...,2,H,W] (Fx,Fy) -> [...,2,H,W] (|F|, angle)."""
    return np.stack([np.linalg.norm(F, axis=-3), np.arctan2(F[..., 1, :, :], F[..., 0, :, :])], -3)


def valid_mask(mask, border=BORDER, dilate=DILATE):
    """Pixels used for loss and metrics: dilated cell mask minus an image-edge band."""
    v = binary_dilation(mask, iterations=dilate)
    if border:
        v[:border], v[-border:], v[:, :border], v[:, -border:] = False, False, False, False
    return v


class CellStore:
    """All frames of the requested cells in RAM as float16.
    M: cell mask (crop centring); V: valid pixels for loss/metrics;
    bad: frames flagged by mp.qc (never used as targets)."""

    def __init__(self, root, cells, qc_csv=None, border=BORDER, force_csv=None):
        bl = Baselines(root, force_csv=force_csv)
        qc = pd.read_csv(qc_csv) if qc_csv else None
        self.cells = {}
        for c in cells:
            d = load_cell(root, c, bl)
            bad = np.zeros(len(d["t"]), bool)
            if qc is not None:
                flagged = set(qc[(qc.cell == c) & qc.bad].t)
                bad = np.isin(d["t"], list(flagged))
            self.cells[c] = {
                "t": d["t"],
                "Z": d["zyxin"].astype(np.float16),
                "F": d["F"].astype(np.float16),
                "M": d["mask"],
                "V": np.stack([valid_mask(m, border) for m in d["mask"]]),
                "bad": bad,
            }


def _dihedral(z, F, m, rng):
    """Same random flip/transpose for every frame; rotate the force vectors to match.
    z [T,H,W], F [...,2,H,W] (Fx,Fy; any leading dims, e.g. several target frames), m [H,W]."""
    if rng.random() < 0.5:   # transpose: x <-> y
        z, F, m = z.swapaxes(-1, -2), F[..., ::-1, :, :].swapaxes(-1, -2), m.T
    if rng.random() < 0.5:   # flip columns: x -> -x
        z, F, m = z[..., ::-1], F[..., ::-1] * np.array([-1, 1])[:, None, None], m[:, ::-1]
    if rng.random() < 0.5:   # flip rows: y -> -y
        z, F, m = z[..., ::-1, :], F[..., ::-1, :] * np.array([1, -1])[:, None, None], m[::-1]
    return z, F, m


class FrameDataset(Dataset):
    """Draw training crops or enumerate held-out frames after quality control."""

    def __init__(self, store, cells, train=True, samples_per_epoch=2000, seed=0):
        self.store, self.train = store, train
        self.samples_per_epoch = samples_per_epoch
        self.rng = np.random.default_rng(seed)
        self.index = [(c, j) for c in cells for j in np.flatnonzero(~store.cells[c]["bad"])]
        if not self.index:
            raise ValueError("No frames available after quality control")

    def __len__(self):
        return self.samples_per_epoch if self.train else len(self.index)

    def __getitem__(self, n):
        c, j = self.index[self.rng.integers(len(self.index))] if self.train else self.index[n]
        d = self.store.cells[c]
        z = d["Z"][j].astype(np.float32)
        f = d["F"][j].astype(np.float32)
        mask = d["M"][j]
        stacked = np.stack([z, d["V"][j].astype(np.float32)])
        if self.train:
            stacked, f, mask = self._crop(stacked, f, mask, self.rng)
            stacked, f, mask = _dihedral(stacked, f, mask, self.rng)
        else:
            stacked, f, mask = self._pad(stacked, f, mask)
        x = torch.from_numpy(np.ascontiguousarray(stacked[:1]))
        y = torch.from_numpy(to_angmag(np.ascontiguousarray(f)).astype(np.float32))
        return {"x": x, "y": y, "mask": torch.from_numpy(stacked[1] > 0.5),
                "cell": c, "t": int(d["t"][j])}

    @staticmethod
    def _crop(z, F, m, rng):
        H, W = m.shape
        rr, cc = np.nonzero(m)
        if len(rr) == 0:
            r0, c0 = (H - CROP) // 2, (W - CROP) // 2
        else:  # random crop whose centre is a random in-cell pixel
            p = rng.integers(len(rr))
            r0 = int(np.clip(rr[p] - CROP // 2, 0, H - CROP))
            c0 = int(np.clip(cc[p] - CROP // 2, 0, W - CROP))
        s = (slice(r0, r0 + CROP), slice(c0, c0 + CROP))
        return z[:, s[0], s[1]], F[..., s[0], s[1]], m[s]

    @staticmethod
    def _pad(z, F, m):
        H, W = m.shape
        ph, pw = (-H) % PAD_MULT, (-W) % PAD_MULT
        sp = ((0, ph), (0, pw))
        return (np.pad(z, ((0, 0),) + sp), np.pad(F, ((0, 0),) * (F.ndim - 2) + sp),
                np.pad(m, sp))


def seed_worker(worker_id):
    """DataLoader worker_init_fn. torch gives every worker a different base seed each
    epoch (derived from torch.manual_seed), so windows, crops and flips differ across
    workers and epochs but stay reproducible."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)
