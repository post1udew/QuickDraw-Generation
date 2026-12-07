import json

import numpy as np
import torch

from common import CLASSES, IMAGE_SIZE


def read_samples(path, dataset_id, split, method, nfe):
    with np.load(path, allow_pickle=False) as archive:
        data = archive["images"]
        labels = archive["labels"]
        metadata = json.loads(archive["metadata"].item())
    expected = {"format": 1, "dataset_sha256": dataset_id, "split": split, "method": method, "nfe": nfe}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{path} does not match this evaluation condition")
    if data.dtype != np.uint8 or data.shape != (len(labels), IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"{path} has invalid image data")
    if labels.dtype != np.int64 or labels.ndim != 1 or np.any((labels < 0) | (labels >= len(CLASSES))):
        raise ValueError(f"{path} has invalid class labels")
    return data, labels, metadata


def polynomial_sum(x, y, chunk):
    total = torch.zeros((), device=x.device, dtype=torch.float64)
    for rows in x.split(chunk):
        kernel = (rows @ y.mT).div_(x.shape[1]).add_(1).pow_(3)
        total += kernel.sum(dtype=torch.float64)
    return total


def self_kernel_off_diagonal(x, chunk):
    diagonal = x.square().mean(dim=1).add_(1).pow_(3).sum(dtype=torch.float64)
    return (polynomial_sum(x, x, chunk) - diagonal) / (len(x) * (len(x) - 1))


class SketchMMD:
    """Unbiased squared MMD with a cubic polynomial kernel in sketch feature space."""

    def __init__(self, real, chunk=512):
        if len(real) < 2:
            raise ValueError("Sketch-MMD needs at least two real samples")
        self.real = real
        self.chunk = chunk
        self.real_term = self_kernel_off_diagonal(real, chunk)

    def __call__(self, generated):
        if len(generated) < 2:
            raise ValueError("Sketch-MMD needs at least two generated samples")
        generated_term = self_kernel_off_diagonal(generated, self.chunk)
        cross_term = polynomial_sum(generated, self.real, self.chunk) / (len(self.real) * len(generated))
        return (self.real_term + generated_term - 2 * cross_term).item()


def feature_diversity(vectors):
    return torch.pdist(vectors).mean().item()


def confusion_matrix(target, predicted):
    result = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    np.add.at(result, (target, predicted), 1)
    return result.tolist()


def to_class_indices(labels, device):
    return {int(label): torch.as_tensor(np.flatnonzero(labels == label), device=device) for label in np.unique(labels)}
