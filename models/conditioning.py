import math

import torch


def time_frequencies(embedding_dim):
    return math.tau * torch.exp(torch.linspace(0, math.log(16), embedding_dim // 2))


def time_encoding(time, frequencies):
    phase = time.reshape(-1, 1) * frequencies
    return torch.cat((phase.sin(), phase.cos()), dim=1)
