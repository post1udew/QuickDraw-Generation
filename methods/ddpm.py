import torch
from diffusers import DDIMScheduler, DDPMScheduler
from torch.nn import functional as F


class DDPM:
    def __init__(self, num_train_timesteps=1000):
        self.num_train_timesteps = num_train_timesteps
        self.scheduler = DDPMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_schedule="squaredcos_cap_v2",
            prediction_type="epsilon",
        )

    def loss(self, model, images, labels):
        indices = torch.randint(self.num_train_timesteps, (len(images),), device=images.device)
        times = indices.float() / (self.num_train_timesteps - 1)
        noise = torch.randn_like(images)
        noisy = self.scheduler.add_noise(images, noise, indices)
        loss = F.mse_loss(model(noisy, times, times, labels), noise)
        return loss, loss.detach()

    def trajectory(self, model, noise, labels, steps):
        scheduler = DDIMScheduler.from_config(self.scheduler.config, timestep_spacing="trailing")
        scheduler.set_timesteps(steps)
        scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(noise.device)
        scheduler.final_alpha_cumprod = scheduler.final_alpha_cumprod.to(noise.device)
        state = noise
        for index in scheduler.timesteps.tolist():
            times = state.new_full((len(state),), index / (self.num_train_timesteps - 1))
            epsilon = model(state, times, times, labels)
            state = scheduler.step(epsilon, index, state, eta=0.0).prev_sample
            yield state
