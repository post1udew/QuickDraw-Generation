import math
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from common import CLASSES


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, embedding_dim):
        super().__init__()
        self.norm_in = nn.GroupNorm(8, in_channels)
        self.conv_in = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.condition = nn.Linear(embedding_dim, out_channels)
        self.norm_out = nn.GroupNorm(8, out_channels)
        self.conv_out = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, image, embedding):
        hidden = self.conv_in(F.silu(self.norm_in(image)))
        hidden = hidden + self.condition(F.silu(embedding))[:, :, None, None]
        hidden = self.conv_out(F.silu(self.norm_out(hidden)))
        return hidden + self.skip(image)


class TinyUNet(nn.Module):
    """Class-conditional single-head U-Net with a shared (t, t-r) interface."""

    def __init__(self, channels=(32, 64, 128), embedding_dim=128, blocks_per_scale=2):
        super().__init__()
        if len(channels) != 3 or any(width < 8 or width % 8 for width in channels):
            raise ValueError("TinyUNet requires three widths divisible by eight")
        if embedding_dim < 4 or embedding_dim % 2 or blocks_per_scale < 1:
            raise ValueError("Use an even embedding dimension >= 4 and at least one block per scale")
        self.register_buffer(
            "frequencies", math.tau * torch.exp(torch.linspace(0, math.log(16), embedding_dim // 2)),
            persistent=False,
        )
        self.time = nn.Sequential(nn.Linear(embedding_dim, embedding_dim), nn.SiLU(), nn.Linear(embedding_dim, embedding_dim))
        self.interval = nn.Sequential(nn.Linear(embedding_dim, embedding_dim), nn.SiLU(), nn.Linear(embedding_dim, embedding_dim))
        self.classes = nn.Embedding(len(CLASSES), embedding_dim)
        self.input = nn.Conv2d(1, channels[0], 3, padding=1)
        self.encoder = nn.ModuleList([
            nn.ModuleList(ResidualBlock(width, width, embedding_dim) for _ in range(blocks_per_scale))
            for width in channels
        ])
        self.down = nn.ModuleList(
            nn.Conv2d(source, target, 3, stride=2, padding=1)
            for source, target in pairwise(channels)
        )
        self.up = nn.ModuleList(
            nn.Conv2d(source, target, 3, padding=1)
            for source, target in pairwise(reversed(channels))
        )
        self.decoder = nn.ModuleList([
            nn.ModuleList([
                ResidualBlock(2 * width, width, embedding_dim),
                *(ResidualBlock(width, width, embedding_dim) for _ in range(blocks_per_scale - 1)),
            ]) for width in channels[-2::-1]
        ])
        self.output = nn.Sequential(nn.GroupNorm(8, channels[0]), nn.SiLU(), nn.Conv2d(channels[0], 1, 3, padding=1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def time_encoding(self, time):
        phase = time.reshape(-1, 1) * self.frequencies
        return torch.cat((phase.sin(), phase.cos()), dim=1)

    def forward(self, image, r, t, labels):
        embedding = self.time(self.time_encoding(t))
        embedding = embedding + self.interval(self.time_encoding(t - r)) + self.classes(labels)
        hidden = self.input(image)
        skips = []
        for index, blocks in enumerate(self.encoder):
            for block in blocks:
                hidden = block(hidden, embedding)
            if index < len(self.down):
                skips.append(hidden)
                hidden = self.down[index](hidden)
        for up, blocks, skip in zip(self.up, self.decoder, reversed(skips)):
            hidden = up(F.interpolate(hidden, size=skip.shape[-2:], mode="nearest"))
            hidden = torch.cat((hidden, skip), dim=1)
            for block in blocks:
                hidden = block(hidden, embedding)
        return self.output(hidden)
