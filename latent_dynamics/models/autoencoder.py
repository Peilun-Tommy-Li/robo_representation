"""Convolutional encoder (K stacked frames -> latent) and decoder (latent -> one frame).

Normalization in the conv stacks matters: without it, scenes with a small moving foreground
(e.g. the pendulum) sit on the mean-image plateau for thousands of steps; GroupNorm escapes it
within a few hundred (see README). GroupNorm is batch-size independent and has no train/eval mode.
"""
import torch
import torch.nn as nn


def _norm(kind, channels):
    """List with the normalization layer, or empty for 'none' (keeps layer indices of old checkpoints)."""
    if kind in (None, "none"):
        return []
    if kind == "gn":
        return [nn.GroupNorm(min(8, channels), channels)]
    if kind == "bn":
        return [nn.BatchNorm2d(channels)]
    raise ValueError(f"unknown norm '{kind}' (none | gn | bn)")


class Encoder(nn.Module):
    def __init__(self, in_channels, latent_dim, image_size=64, base_channels=32, hidden=256, norm="gn"):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError("image_size must be a multiple of 16")
        c = base_channels
        chs = [c, 2 * c, 4 * c, 8 * c]
        layers, cin = [], in_channels
        for cout in chs:
            layers += [nn.Conv2d(cin, cout, 4, stride=2, padding=1)] + _norm(norm, cout) + [nn.SiLU()]
            cin = cout
        self.conv = nn.Sequential(*layers)
        s = image_size // 16
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(chs[-1] * s * s, hidden), nn.SiLU(),
                                nn.Linear(hidden, latent_dim))

    def forward(self, x):
        return self.fc(self.conv(x))


class Decoder(nn.Module):
    def __init__(self, latent_dim, out_channels=3, image_size=64, base_channels=32, hidden=256, norm="gn"):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError("image_size must be a multiple of 16")
        c = base_channels
        chs = [8 * c, 4 * c, 2 * c, c]
        self.s, self.c0 = image_size // 16, chs[0]
        self.fc = nn.Sequential(nn.Linear(latent_dim, hidden), nn.SiLU(),
                                nn.Linear(hidden, self.c0 * self.s * self.s), nn.SiLU())
        layers, cin = [], chs[0]
        for cout in chs[1:]:
            layers += [nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1)] + _norm(norm, cout) + [nn.SiLU()]
            cin = cout
        layers += [nn.ConvTranspose2d(cin, out_channels, 4, stride=2, padding=1)]
        self.deconv = nn.Sequential(*layers)

    def forward(self, z):
        h = self.fc(z).view(-1, self.c0, self.s, self.s)
        return torch.sigmoid(self.deconv(h))
