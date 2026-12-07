import torch
from torch.func import jvp

from methods.fm import linear_path


class MeanFlow:
    def __init__(
        self, equal_time_fraction=0.75, time_distribution="logit_normal",
        logit_mean=-0.4, logit_std=1.0, loss_power=1.0, loss_epsilon=0.001,
        interval_time_distribution=None,
    ):
        if not 0 <= equal_time_fraction <= 1:
            raise ValueError("equal_time_fraction must lie in [0, 1]")
        if time_distribution not in ("uniform", "logit_normal"):
            raise ValueError(f"Unknown time distribution {time_distribution!r}")
        if interval_time_distribution not in (None, "uniform", "logit_normal"):
            raise ValueError(f"Unknown interval time distribution {interval_time_distribution!r}")
        if logit_std <= 0 or loss_power < 0 or loss_epsilon <= 0:
            raise ValueError("Invalid MeanFlow loss weight or logit standard deviation")
        self.equal_time_fraction = equal_time_fraction
        self.time_distribution = time_distribution
        self.interval_time_distribution = interval_time_distribution
        self.logit_mean = logit_mean
        self.logit_std = logit_std
        self.loss_power = loss_power
        self.loss_epsilon = loss_epsilon

    def _draw_pair(self, batch_size, device, distribution):
        if distribution == "logit_normal":
            pair = torch.randn(2, batch_size, device=device)
            return (pair * self.logit_std + self.logit_mean).sigmoid()
        return torch.rand(2, batch_size, device=device)

    def times(self, batch_size, device):
        pair = self._draw_pair(batch_size, device, self.time_distribution)
        t = torch.maximum(pair[0], pair[1])
        interval_count = round(batch_size * (1 - self.equal_time_fraction))
        interval_indices = torch.randperm(batch_size, device=device)[:interval_count]
        intervals = pair[:, interval_indices]
        if self.interval_time_distribution and interval_count:
            intervals = self._draw_pair(interval_count, device, self.interval_time_distribution)
            t[interval_indices] = torch.maximum(intervals[0], intervals[1])
        r = t.clone()
        r[interval_indices] = torch.minimum(intervals[0], intervals[1])
        return r, t, interval_indices

    def loss(self, model, images, labels):
        r, t, intervals = self.times(len(images), images.device)
        noisy, velocity = linear_path(images, t)
        prediction = model(noisy, r, t, labels)
        target = velocity.clone()
        # GroupNorm and convolutions operate per image. Only nonzero intervals need a JVP.
        if intervals.numel():
            interval_labels = labels[intervals]

            def field(z_in, r_in, t_in):
                return model(z_in, r_in, t_in, interval_labels)

            z_part, r_part, t_part = noisy[intervals], r[intervals], t[intervals]
            with torch.no_grad():
                _, derivative = jvp(
                    field, (z_part, r_part, t_part),
                    (velocity[intervals], torch.zeros_like(r_part), torch.ones_like(t_part)),
                )
                target[intervals] -= (t_part - r_part)[:, None, None, None] * derivative
        error = (prediction - target).square().flatten(1)
        squared_l2 = error.sum(dim=1)
        weight = (squared_l2.detach() + self.loss_epsilon).pow(-self.loss_power)
        return (weight * squared_l2).mean(), error.detach().mean()

    def trajectory(self, model, noise, labels, steps):
        state = noise
        for index in range(steps, 0, -1):
            t = state.new_full((len(state),), index / steps)
            r = state.new_full((len(state),), (index - 1) / steps)
            state = state - (t - r)[:, None, None, None] * model(state, r, t, labels)
            yield state
