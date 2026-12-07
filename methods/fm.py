import torch
from torch.nn import functional as F


def linear_path(images, times):
    noise = torch.randn_like(images)
    t = times[:, None, None, None]
    return (1 - t) * images + t * noise, noise - images


class FlowMatching:
    def loss(self, model, images, labels):
        t = torch.rand(len(images), device=images.device)
        noisy, target = linear_path(images, t)
        loss = F.mse_loss(model(noisy, t, t, labels), target)
        return loss, loss.detach()

    def trajectory(self, model, noise, labels, steps):
        state = noise
        for index in range(steps, 0, -1):
            t = state.new_full((len(state),), index / steps)
            state = state - model(state, t, t, labels) / steps
            yield state
