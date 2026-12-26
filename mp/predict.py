"""Predict a traction field from one normalized 2D fluorescence array."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mp.models import TractionNet
from mp.seqdata import PAD_MULT


def load_model(run, device, dino_repo, dino_weights):
    cfg = json.loads((run / "config.json").read_text())
    if cfg.get("arch", "dino") != "dino" or cfg.get("mixer2d", "transformer") != "transformer":
        raise ValueError("Expected a TractionNet checkpoint")
    if not (dino_repo / "hubconf.py").is_file() or not dino_weights.is_file():
        raise FileNotFoundError("Set --dino-repo and --dino-weights as described in the README")
    model = TractionNet(str(dino_repo), str(dino_weights))
    state = torch.load(run / "model_state.pt", map_location="cpu", weights_only=True)
    required = {k for k in model.state_dict() if not k.startswith("dino.")}
    if set(state) != required:
        raise ValueError(f"Checkpoint keys do not match the model: {set(state) ^ required}")
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, image, device):
    if image.ndim != 2 or not image.size or not np.isfinite(image).all() or image.min() < 0:
        raise ValueError("Expected a nonempty, finite, nonnegative H x W fluorescence array")
    h, w = image.shape
    size = ((max(h, w) + PAD_MULT - 1) // PAD_MULT) * PAD_MULT
    padded = np.pad(image.astype(np.float32), ((0, size-h), (0, size-w)))
    x = torch.from_numpy(padded)[None, None].to(device)
    y = model(x)
    m, theta = y[0, :, :h, :w].cpu().numpy()
    if not np.isfinite(m).all() or not np.isfinite(theta).all():
        raise ValueError("Non-finite prediction")
    return dict(magnitude=m, angle=theta, Fx=m*np.cos(theta), Fy=m*np.sin(theta))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path, help="Normalized fluorescence (.npy)")
    ap.add_argument("output", type=Path, help="New output file (.npz)")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--dino-repo", type=Path, default=Path("weights/dinov2_repo"))
    ap.add_argument("--dino-weights", type=Path, default=Path("weights/dinov2_vitb14_pretrain.pth"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        ap.error("Choose a new .npz output path")
    image = np.load(args.image, allow_pickle=False)
    model = load_model(args.run, args.device, args.dino_repo, args.dino_weights)
    fields = predict(model, image, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **fields)
    print(f"Saved {image.shape} prediction to {args.output}")


if __name__ == "__main__":
    main()
