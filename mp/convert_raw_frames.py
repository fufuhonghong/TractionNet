"""Convert the processed TFM frames of Schmitt et al. into the layout used by this repository.

Each original frame is a float32 array [8, L, L] with channels
    [u_x, u_y, F_x, F_y, mask, forcemask, zyxin, other_protein]
(L = 992, 0.17 um per pixel). The converted frame keeps
    [F_x, F_y, mask, zyxin, other_protein]
after 2x2 mean pooling (0.34 um per pixel), stored as float16 and named frame_XXXX.npy,
where XXXX is the frame index taken from the original file name (<prefix>_<index>.npy).
The mask is stored as the pooled fraction of in-cell pixels (threshold at > 0 later).
Other files in the folders (for example the baseline csv files) are copied unchanged.

Usage: python -m mp.convert_raw_frames <raw_root> <out_root>
The conversion is resumable: frames whose output already exists are skipped.
"""
import argparse
import os
import shutil

import numpy as np

KEEP = [2, 3, 4, 6, 7]
POOL = 2


def pool2d(x, k):
    c, h, w = x.shape
    h, w = h - h % k, w - w % k
    return x[:, :h, :w].reshape(c, h // k, k, w // k, k).mean(axis=(2, 4))


def convert_frame(x):
    """[8, L, L] float array -> [5, L/2, L/2] float16 array."""
    assert x.shape[0] >= 8, x.shape
    return pool2d(x[KEEP].astype(np.float32), POOL).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_root")
    ap.add_argument("out_root")
    a = ap.parse_args()
    n = 0
    for folder, _, files in sorted(os.walk(a.raw_root)):
        rel = os.path.relpath(folder, a.raw_root)
        odir = os.path.normpath(os.path.join(a.out_root, rel))
        for f in sorted(files):
            src = os.path.join(folder, f)
            if f.startswith("."):
                continue
            os.makedirs(odir, exist_ok=True)
            if not f.endswith(".npy"):
                dst = os.path.join(odir, f)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
                continue
            idx = int(f.rsplit("_", 1)[-1].split(".")[0])
            out = os.path.join(odir, f"frame_{idx:04d}.npy")
            if os.path.exists(out):
                continue
            np.save(out + ".tmp.npy", convert_frame(np.load(src)))
            os.replace(out + ".tmp.npy", out)
            n += 1
    print(f"converted {n} frames")


if __name__ == "__main__":
    main()
