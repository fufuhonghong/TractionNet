"""TractionNet predicts normalized magnitude and orientation from fluorescence."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNeXtBlock(nn.Module):
    def __init__(self, ch, kernel=7, inv=4, dropout=0.1):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, kernel, padding=kernel // 2, groups=ch)
        self.bn = nn.BatchNorm2d(ch)
        self.pw1 = nn.Conv2d(ch, ch * inv, 1)
        self.pw2 = nn.Conv2d(ch * inv, ch, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.pw2(F.gelu(self.pw1(self.bn(self.dw(x)))))
        return x + self.drop(y)


def blocks(ch, n, **kw):
    return nn.Sequential(*[ConvNeXtBlock(ch, **kw) for _ in range(n)])


class Encoder(nn.Module):
    """Returns skips at L, L/4, L/16, L/64 with C, 2C, 4C, 8C channels."""

    def __init__(self, in_ch=1, C=4, n_layers=3, n_blocks=4, ds=4):
        super().__init__()
        self.pre = nn.Sequential(nn.Conv2d(in_ch, C, 3, padding=1), blocks(C, n_blocks))
        self.skips = nn.ModuleList([blocks(C, n_blocks)])
        self.downs = nn.ModuleList()
        ch = C
        for _ in range(n_layers):
            self.downs.append(nn.Sequential(blocks(ch, n_blocks), nn.BatchNorm2d(ch),
                                            nn.Conv2d(ch, 2 * ch, ds, stride=ds), nn.GELU()))
            ch *= 2
            self.skips.append(blocks(ch, n_blocks))
        self.channels = [C * 2 ** i for i in range(n_layers + 1)]

    def forward(self, x):
        x = self.pre(x)
        out = [self.skips[0](x)]
        for down, skip in zip(self.downs, self.skips[1:]):
            x = down(x)
            out.append(skip(x))
        return out


class Decoder(nn.Module):
    def __init__(self, channels, n_blocks=4, ds=4, out_ch=2):
        super().__init__()
        self.ds = ds
        self.fuse = nn.ModuleList()
        self.nodes = nn.ModuleList()
        for i in range(len(channels) - 1, 0, -1):
            self.fuse.append(nn.Conv2d(channels[i] + channels[i - 1], channels[i - 1], 1))
            self.nodes.append(blocks(channels[i - 1], n_blocks))
        C = channels[0]
        self.head = nn.Sequential(blocks(C, n_blocks, inv=8), nn.Conv2d(C, out_ch, 3, padding=1))

    def forward(self, skips):
        x = skips[-1]
        for j, (fuse, node) in enumerate(zip(self.fuse, self.nodes)):
            s = skips[-2 - j]
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = node(fuse(torch.cat([x, s], 1)))
        return self.head(x)


class Mixer2D(nn.Module):
    """Spatial transformer on the DINOv2 token grid."""

    def __init__(self, d, n_layers=2):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, 4, 4*d, dropout=0.1,
                                            batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layers)

    def forward(self, f):
        B, d, h, w = f.shape
        rows = self.norm(f.permute(0, 2, 3, 1).reshape(B, h*w, d))
        out = self.tf(rows)
        return f + out.view(B, h, w, d).permute(0, 3, 1, 2)


class TractionNet(nn.Module):
    """Single-frame inference with a frozen DINOv2 ViT-B/14 encoder."""

    ZSCALE = 6.0

    def __init__(self, dino_repo, dino_weights, C=4, n_layers=3, n_blocks=4, d=64, out_ch=2,
                 layers=(3, 7, 11), inject=(1, 2, 3)):
        super().__init__()
        self.enc = Encoder(1, C, n_layers, n_blocks)
        self.dec = Decoder(self.enc.channels, n_blocks, out_ch=out_ch)
        vit = torch.hub.load(dino_repo, "dinov2_vitb14", source="local", pretrained=False)
        if dino_weights:
            vit.load_state_dict(torch.load(dino_weights, map_location="cpu", weights_only=True))
        for p in vit.parameters():
            p.requires_grad_(False)
        self.dino = vit.eval()
        self.layers, self.inject = list(layers), tuple(inject)
        self.proj = nn.Sequential(nn.Conv2d(768 * len(layers), d, 1), nn.GELU(), nn.Conv2d(d, d, 1))
        self.mixer2d = Mixer2D(d)
        self.adapt = nn.ModuleDict({str(l): nn.Conv2d(d, self.enc.channels[l], 1) for l in self.inject})
        for m in self.adapt.values():
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def train(self, mode=True):
        super().train(mode)
        self.dino.eval()
        return self

    def dino_features(self, x):  # x [B,1,L,L] normalised zyxin
        L = x.shape[-1]
        n = L // 8
        z = (x / self.ZSCALE).clamp(0, 1)
        z = F.interpolate(z, size=(n * 14, n * 14), mode="bilinear", align_corners=False)
        z = (z.repeat(1, 3, 1, 1) - self.im_mean) / self.im_std
        with torch.no_grad():
            feats = self.dino.get_intermediate_layers(z, n=self.layers, reshape=True)
        f = self.proj(torch.cat(feats, 1))              # [B,d,L/8,L/8]
        return self.mixer2d(f)

    def forward(self, x):  # x [B,1,L,L]
        skips = self.enc(x)
        f = self.dino_features(x)
        out = []
        for l, s in enumerate(skips):
            if l in self.inject:
                s = s + self.adapt[str(l)](F.interpolate(f, size=s.shape[-2:], mode="bilinear",
                                                         align_corners=False))
            out.append(s)
        return self.dec(out)

    def trainable_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("dino.")}


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ---------------------------------------------------------------- loss / metrics
def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def am_loss(pred, target, mask=None):
    """Official 'am' loss: 10*MSE(|F|) + mean wrapped angle^2 on target>0 pixels.
    pred/target: [B,2,H,W] = (magnitude, angle); mask [B,H,W] bool restricts both
    terms to valid pixels (dilated cell mask away from the FTTC border artefact)."""
    if mask is None:
        mask = torch.ones_like(target[:, 0], dtype=torch.bool)
    if not mask.any():
        z = pred.sum() * 0
        return z, z.detach(), z.detach()
    mag_err = ((pred[:, 0] - target[:, 0]) ** 2)[mask].mean()
    nz = mask & (target[:, 0] > 0)
    ang_err = (wrap(target[:, 1] - pred[:, 1]) ** 2)[nz].mean() if nz.any() else pred.sum() * 0
    return 10 * mag_err + ang_err, mag_err.detach(), ang_err.detach()
