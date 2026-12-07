import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch.func import jvp

from common import CLASSES, IMAGE_SIZE, resolve_classes, write_npz
from models import build_model
from runtime import load_config
from sample import noise_bank


class BackboneTests(unittest.TestCase):
    def test_attention_backbones_support_meanflow_jvp(self):
        image = torch.randn(2, 1, IMAGE_SIZE, IMAGE_SIZE)
        r = torch.tensor([0.1, 0.3])
        t = torch.tensor([0.7, 0.8])
        labels = torch.tensor([5, 6])
        tangents = (torch.ones_like(image), torch.zeros_like(r), torch.ones_like(t))
        cases = {
            "attention-unet": {"channels": [8, 16, 24], "blocks_per_scale": 1, "embedding_dim": 16},
            "dit": {"patch_size": 4, "width": 16, "depth": 1},
        }
        for name, overrides in cases.items():
            with self.subTest(backbone=name):
                config = load_config("meanflow", backbone=name)
                config["model"].update(overrides)
                model = build_model(config)

                def field(z, start, stop):
                    return model(z, start, stop, labels)

                output, derivative = jvp(field, (image, r, t), tangents)
                self.assertEqual(output.shape, image.shape)
                self.assertEqual(derivative.shape, image.shape)
                self.assertTrue(torch.isfinite(derivative).all())

    def test_noise_for_class_subset_matches_a_legacy_full_bank(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            dataset = SimpleNamespace(fingerprint="fixture")
            count, seed = 3, 42
            shape = (len(CLASSES) * count, 1, IMAGE_SIZE, IMAGE_SIZE)
            original = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
            labels = np.repeat(np.arange(len(CLASSES), dtype=np.int64), count)
            write_npz(
                folder / "full/noise.npz", noise=original.numpy(), labels=labels,
                metadata={"dataset_sha256": dataset.fingerprint, "split": "val", "seed": seed, "per_class": count},
            )
            full, _, _ = noise_bank(folder / "full", dataset, "val", count, seed)
            classes = resolve_classes("猫,自行车")
            subset, subset_labels, _ = noise_bank(folder / "subset", dataset, "val", count, seed, classes)
            self.assertEqual(classes, ["bicycle", "cat"])
            self.assertEqual(subset_labels.tolist(), [5, 5, 5, 6, 6, 6])
            torch.testing.assert_close(full, original, rtol=0, atol=0)
            torch.testing.assert_close(subset, original[5 * count:7 * count], rtol=0, atol=0)
