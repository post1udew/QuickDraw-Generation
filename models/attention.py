from contextlib import nullcontext

from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class SelfAttention(nn.Module):
    """Self-attention with a math backend for the MeanFlow forward-mode derivative."""

    def __init__(self, width, heads, math_attention=False):
        super().__init__()
        if heads < 1 or width % heads:
            raise ValueError("Attention width must be divisible by the number of heads")
        self.heads = heads
        self.head_width = width // heads
        self.math_attention = math_attention
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(self, tokens):
        batch, length, width = tokens.shape
        projected = self.qkv(tokens).reshape(batch, length, 3, self.heads, self.head_width)
        query, key, value = projected.permute(2, 0, 3, 1, 4).unbind(0)
        context = sdpa_kernel(SDPBackend.MATH) if self.math_attention else nullcontext()
        with context:
            attended = F.scaled_dot_product_attention(query, key, value)
        return self.output(attended.transpose(1, 2).reshape(batch, length, width))


class SpatialAttention(nn.Module):
    def __init__(self, channels, heads, math_attention=False):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attention = SelfAttention(channels, heads, math_attention)

    def forward(self, image):
        tokens = image.flatten(2).transpose(1, 2)
        attended = self.attention(self.norm(tokens))
        return image + attended.transpose(1, 2).reshape_as(image)
