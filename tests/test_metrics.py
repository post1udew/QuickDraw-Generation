import unittest

import torch

from evaluation.metrics import SketchMMD


class SketchMMDTests(unittest.TestCase):
    def test_unbiased_polynomial_estimate_with_unequal_counts(self):
        real = torch.tensor([[1.0, 2.0], [2.0, 1.0], [0.5, 0.0]], dtype=torch.float64)
        generated = torch.tensor([[0.5, 0.5], [1.0, 1.0]], dtype=torch.float64)

        def kernel(left, right):
            return (1 + left.dot(right).item() / len(left)) ** 3

        def off_diagonal_mean(rows):
            pairs = [kernel(first, second) for i, first in enumerate(rows)
                     for j, second in enumerate(rows) if i != j]
            return sum(pairs) / len(pairs)

        cross = sum(kernel(first, second) for first in real for second in generated)
        expected = off_diagonal_mean(real) + off_diagonal_mean(generated) - 2 * cross / (len(real) * len(generated))
        self.assertAlmostEqual(SketchMMD(real, chunk=1)(generated), expected)
