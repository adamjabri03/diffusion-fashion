"""U-Net compact conditionné par le temps et (optionnellement) par la classe.

Architecture (Fashion-MNIST 28x28, base=32, mults=(1,2,2)) :
    28x28 (32 canaux) -> 14x14 (64) -> 7x7 (64, + attention) -> remontée symétrique
Environ 2 à 4 millions de paramètres : largement sous les 12 Go de VRAM.

La classe "nulle" (indice num_classes) sert au classifier-free guidance :
pendant l'entraînement on remplace l'étiquette par la classe nulle avec une
probabilité p_uncond, ce qui apprend aussi le modèle non conditionnel.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalEmbedding(nn.Module):
    """Encodage sinusoïdal du pas de temps t (comme dans les Transformers)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=1)


def _groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(cin), cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, cout)
        self.norm2 = nn.GroupNorm(_groups(cout), cout)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Auto-attention sur les pixels (utilisée seulement à basse résolution)."""

    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(ch), ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x).flatten(2).transpose(1, 2)  # (B, HW, C)
        y, _ = self.attn(y, y, y, need_weights=False)
        return x + y.transpose(1, 2).reshape(b, c, h, w)


class ResAttn(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout, use_attn):
        super().__init__()
        self.res = ResBlock(cin, cout, emb_dim, dropout)
        self.attn = AttnBlock(cout) if use_attn else nn.Identity()

    def forward(self, x, emb):
        return self.attn(self.res(x, emb))


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x, emb=None):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x, emb=None):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        img_size: int = 28,
        base_channels: int = 32,
        channel_mults=(1, 2, 2),
        num_res_blocks: int = 2,
        attn_resolutions=(7,),
        dropout: float = 0.1,
        num_classes: int = 10,
    ):
        super().__init__()
        self.num_classes = num_classes
        emb_dim = base_channels * 4

        self.time_emb = nn.Sequential(
            SinusoidalEmbedding(base_channels),
            nn.Linear(base_channels, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        # +1 : la classe "nulle" pour le classifier-free guidance
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim) if num_classes > 0 else None

        self.inc = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # --- Descente ---
        self.down = nn.ModuleList()
        skip_ch = [base_channels]
        cur, res = base_channels, img_size
        for i, m in enumerate(channel_mults):
            out = base_channels * m
            for _ in range(num_res_blocks):
                self.down.append(ResAttn(cur, out, emb_dim, dropout, res in attn_resolutions))
                cur = out
                skip_ch.append(cur)
            if i != len(channel_mults) - 1:
                self.down.append(Downsample(cur))
                skip_ch.append(cur)
                res //= 2

        # --- Milieu ---
        self.mid1 = ResBlock(cur, cur, emb_dim, dropout)
        self.mid_attn = AttnBlock(cur)
        self.mid2 = ResBlock(cur, cur, emb_dim, dropout)

        # --- Remontée ---
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(channel_mults))):
            out = base_channels * m
            for _ in range(num_res_blocks + 1):
                self.up.append(ResAttn(cur + skip_ch.pop(), out, emb_dim, dropout, res in attn_resolutions))
                cur = out
            if i != 0:
                self.up.append(Upsample(cur))
                res *= 2
        assert not skip_ch

        self.out = nn.Sequential(
            nn.GroupNorm(_groups(cur), cur),
            nn.SiLU(),
            nn.Conv2d(cur, in_channels, 3, padding=1),
        )

    def forward(self, x, t, y=None):
        """x : images bruitées, t : pas de temps (B,), y : classes (B,) ou None (=non conditionnel)."""
        emb = self.time_emb(t)
        if self.class_emb is not None:
            if y is None:
                y = torch.full((x.shape[0],), self.num_classes, device=x.device, dtype=torch.long)
            emb = emb + self.class_emb(y)

        h = self.inc(x)
        hs = [h]
        for m in self.down:
            h = m(h, emb)
            hs.append(h)

        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)

        for m in self.up:
            if isinstance(m, Upsample):
                h = m(h, emb)
            else:
                h = m(torch.cat([h, hs.pop()], dim=1), emb)
        return self.out(h)


def build_model(cfg: dict) -> UNet:
    m = cfg["model"]
    d = cfg["data"]
    return UNet(
        in_channels=d["channels"],
        img_size=d["img_size"],
        base_channels=m["base_channels"],
        channel_mults=tuple(m["channel_mults"]),
        num_res_blocks=m["num_res_blocks"],
        attn_resolutions=tuple(m["attn_resolutions"]),
        dropout=m["dropout"],
        num_classes=d["num_classes"],
    )
