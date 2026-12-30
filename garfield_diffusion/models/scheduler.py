"""Noise schedules and the forward and reverse steps of DDPM (Ho et al., 2020)."""

import math

import torch


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(1e-5, 0.999).float()


class NoiseScheduler:
    """DDPM noise scheduler with a linear or cosine beta schedule."""

    def __init__(self, num_timesteps, beta_start=1e-4, beta_end=2e-2, schedule="linear"):
        self.num_timesteps = num_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.schedule = schedule

        if schedule == "cosine":
            self.betas = _cosine_beta_schedule(num_timesteps)
        else:
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps)

        self.alphas = 1. - self.betas
        self.alpha_cum_prod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cum_prod = torch.sqrt(self.alpha_cum_prod)
        self.sqrt_one_minus_alpha_cum_prod = torch.sqrt(1 - self.alpha_cum_prod)

    def to(self, device):
        """Move all schedule tensors to `device`."""

        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_cum_prod = self.alpha_cum_prod.to(device)
        self.sqrt_alpha_cum_prod = self.sqrt_alpha_cum_prod.to(device)
        self.sqrt_one_minus_alpha_cum_prod = self.sqrt_one_minus_alpha_cum_prod.to(device)

        return self

    def add_noise(self, original, noise, t):
        """Forward process: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise

        :param original: clean images x_0, shape (B, C, H, W)
        :param noise: Gaussian noise, shape (B, C, H, W)
        :param t: timesteps, shape (B,)
        :return: noisy images x_t, shape (B, C, H, W)
        """

        batch_size = original.shape[0]

        sqrt_alpha_cum_prod = self.sqrt_alpha_cum_prod[t].reshape(batch_size)
        sqrt_1_minus_alpha_cum_prod = self.sqrt_one_minus_alpha_cum_prod[t].reshape(batch_size)

        # (B,) -> (B, 1, 1, 1), to broadcast over the image dimensions
        for _ in range(len(original.shape) - 1):
            sqrt_alpha_cum_prod = sqrt_alpha_cum_prod.unsqueeze(-1)
            sqrt_1_minus_alpha_cum_prod = sqrt_1_minus_alpha_cum_prod.unsqueeze(-1)

        return sqrt_alpha_cum_prod * original + sqrt_1_minus_alpha_cum_prod * noise

    def sample_prev_timestep(self, xt, noise_pred, t):
        """Reverse process: sample x_{t-1} from x_t and the predicted noise.

            mean     = (x_t - (1 - alpha_t) / sqrt(1 - alpha_bar_t) * noise_pred) / sqrt(alpha_t)
            variance = (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t) * beta_t

        :param xt: noisy images x_t, shape (B, C, H, W)
        :param noise_pred: predicted noise, shape (B, C, H, W)
        :param t: current timestep (int)
        :return: (x_{t-1}, estimate of x_0)
        """
        # Estimate of x_0, used to visualize the denoising process.
        x0 = (xt - self.sqrt_one_minus_alpha_cum_prod[t] * noise_pred) / self.sqrt_alpha_cum_prod[t]
        x0 = torch.clamp(x0, -1., 1.)

        mean = xt - (self.betas[t] * noise_pred) / self.sqrt_one_minus_alpha_cum_prod[t]
        mean = mean / torch.sqrt(self.alphas[t])

        if t == 0:
            return mean, x0

        else:
            variance = (1 - self.alpha_cum_prod[t - 1]) / (1.0 - self.alpha_cum_prod[t])
            variance = variance * self.betas[t]
            sigma = variance ** 0.5
            z = torch.randn_like(xt)

            return mean + sigma * z, x0
