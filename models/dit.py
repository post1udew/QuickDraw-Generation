import torch
from torch import nn

from common import CLASSES, IMAGE_SIZE
from models.attention import SelfAttention
from models.conditioning import time_encoding, time_frequencies


def patch_positions(grid_size, width):
    y, x = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing="ij")
    frequencies = 10000.0 ** (-torch.arange(width // 4) / (width // 4))
    x_phase = x.flatten()[:, None] * frequencies
    y_phase = y.flatten()[:, None] * frequencies
    return torch.cat((x_phase.sin(), x_phase.cos(), y_phase.sin(), y_phase.cos()), dim=1)


def modulate(tokens, shift, scale):
    return tokens * (1 + scale[:, None, :]) + shift[:, None, :]


class DiTBlock(nn.Module):
    def __init__(self, width, heads, math_attention):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.norm_mlp = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attention = SelfAttention(width, heads, math_attention)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(approximate="tanh"), nn.Linear(4 * width, width))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens, condition):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = self.modulation(condition).chunk(6, dim=1)
        attended = self.attention(modulate(self.norm_attention(tokens), shift_attn, scale_attn))
        tokens = tokens + gate_attn[:, None, :] * attended
        hidden = self.mlp(modulate(self.norm_mlp(tokens), shift_mlp, scale_mlp))
        return tokens + gate_mlp[:, None, :] * hidden


class DiT(nn.Module):
    """A pixel-space DiT with 2D positions and time, interval, and class conditioning."""

    def __init__(self, patch_size=2, width=96, depth=8, heads=4, math_attention=False):
        super().__init__()
        if patch_size < 1 or IMAGE_SIZE % patch_size:
            raise ValueError("DiT patch_size must divide the image width")
        if width < 4 or width % 4 or depth < 1:
            raise ValueError("DiT requires width divisible by four and at least one block")
        self.patch_size = patch_size
        self.grid_size = IMAGE_SIZE // patch_size
        self.patch_embed = nn.Conv2d(1, width, kernel_size=patch_size, stride=patch_size)
        self.register_buffer("positions", patch_positions(self.grid_size, width), persistent=False)
        self.register_buffer("frequencies", time_frequencies(width), persistent=False)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.interval = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.classes = nn.Embedding(len(CLASSES), width)
        self.blocks = nn.ModuleList(DiTBlock(width, heads, math_attention) for _ in range(depth))
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.output = nn.Linear(width, patch_size ** 2)
        for layer in (self.modulation[-1], self.output):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, image, r, t, labels):
        condition = self.time(time_encoding(t, self.frequencies))
        condition = condition + self.interval(time_encoding(t - r, self.frequencies)) + self.classes(labels)
        tokens = self.patch_embed(image).flatten(2).transpose(1, 2) + self.positions
        for block in self.blocks:
            tokens = block(tokens, condition)
        shift, scale = self.modulation(condition).chunk(2, dim=1)
        patches = self.output(modulate(self.norm(tokens), shift, scale))
        grid, patch = self.grid_size, self.patch_size
        tiled = patches.reshape(len(image), grid, grid, patch, patch).permute(0, 1, 3, 2, 4)
        return tiled.reshape(len(image), 1, IMAGE_SIZE, IMAGE_SIZE)
