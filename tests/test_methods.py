import unittest
from unittest.mock import patch

import torch
from torch import nn

from methods.fm import FlowMatching
from methods.meanflow import MeanFlow


class AffineField(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.4))

    def forward(self, z, r, t, labels):
        return self.weight * (2 * z + (7 * r + 3 * t)[:, None, None, None])


class MethodTests(unittest.TestCase):
    def test_meanflow_target_uses_fixed_r_and_stops_gradient(self):
        field = AffineField()
        meanflow = MeanFlow(loss_power=0)
        labels = torch.tensor([0, 1])
        r, t = torch.tensor([0.1, 0.6]), torch.tensor([0.7, 0.6])
        noisy = torch.tensor([0.5, 1.0]).reshape(2, 1, 1, 1)
        velocity = torch.tensor([0.2, -0.3]).reshape_as(noisy)
        with (
            patch.object(meanflow, "times", return_value=(r, t, torch.tensor([0]))),
            patch("methods.meanflow.linear_path", return_value=(noisy, velocity)),
        ):
            loss, diagnostic = meanflow.loss(field, noisy, labels)
        basis = 2 * noisy + (7 * r + 3 * t)[:, None, None, None]
        derivative = field.weight.detach() * (2 * velocity + 3)
        target = velocity - (t - r)[:, None, None, None] * derivative
        residual = field.weight.detach() * basis - target
        torch.testing.assert_close(loss, residual.square().mean())
        torch.testing.assert_close(diagnostic, residual.square().mean())
        loss.backward()
        torch.testing.assert_close(field.weight.grad, (2 * residual * basis).mean())

    def test_paper_time_proportions(self):
        r, t, intervals = MeanFlow().times(128, "cpu")
        self.assertEqual(intervals.numel(), 32)
        self.assertEqual((r == t).sum().item(), 96)
        self.assertTrue(torch.all(r <= t))

    def test_uniform_interval_sampler_preserves_the_diagonal(self):
        torch.manual_seed(42)
        original_r, original_t, original_intervals = MeanFlow().times(128, "cpu")
        torch.manual_seed(42)
        r, t, intervals = MeanFlow(interval_time_distribution="uniform").times(128, "cpu")
        torch.testing.assert_close(intervals, original_intervals)
        diagonal = original_r == original_t
        torch.testing.assert_close(t[diagonal], original_t[diagonal])
        self.assertTrue(torch.equal(r == t, diagonal))
        self.assertTrue(torch.all(r <= t))
        self.assertFalse(torch.equal(t[intervals], original_t[intervals]))

    def test_one_euler_step_subtracts_velocity(self):
        noise = torch.tensor([3.0, 4.0]).reshape(2, 1, 1, 1)
        means = torch.tensor([0.2, -0.3]).reshape_as(noise)
        labels = torch.arange(2)

        def ideal_field(z, r, t, labels):
            return z - means[labels]

        output, = FlowMatching().trajectory(ideal_field, noise, labels, 1)
        torch.testing.assert_close(output, means)


if __name__ == "__main__":
    unittest.main()
