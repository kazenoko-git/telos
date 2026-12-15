"""Unconditional 32 × 32 RGB DDPM for Télos Desktop Blueprint Code."""

import math

import torch
from torch import nn
from torch.nn import functional as F

INPUTS = {"images": {"shape": [2, 3, 32, 32], "dtype": "float32"}}


class Block(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.conv = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.time = nn.Linear(64, outgoing)
        self.norm = nn.GroupNorm(8, outgoing)
        self.out = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.skip = nn.Conv2d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, image, time):
        hidden = self.conv(image) + self.time(time)[:, :, None, None]
        return self.skip(image) + self.out(F.silu(self.norm(hidden)))


class ImageDDPM(nn.Module):
    def __init__(self, steps=64):
        super().__init__()
        ticks = torch.linspace(0, 1, steps + 1)
        cosine = torch.cos((ticks + 0.008) / 1.008 * math.pi / 2).square()
        betas = (1 - cosine[1:] / cosine[:-1]).clamp(1e-5, 0.999)
        alphas = 1 - betas
        cumulative = alphas.cumprod(0)
        previous = F.pad(cumulative[:-1], (1, 0), value=1)
        for name, value in {
            "betas": betas, "alphas": alphas, "cumulative": cumulative,
            "variance": betas * (1 - previous) / (1 - cumulative),
            "clean_weight": betas * previous.sqrt() / (1 - cumulative),
            "noisy_weight": (1 - previous) * alphas.sqrt() / (1 - cumulative),
        }.items():
            self.register_buffer(name, value)

        self.time = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.encoder = Block(3, 32)
        self.down = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.middle = nn.ModuleList([Block(64, 64), Block(64, 64)])
        self.up = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.decoder = Block(64, 32)
        self.output = nn.Conv2d(32, 3, 3, padding=1)

    def predict_noise(self, image, step):
        frequencies = torch.exp(torch.arange(32, device=image.device) * (-math.log(10_000) / 31))
        angles = step.float()[:, None] * frequencies[None]
        time = self.time(torch.cat([angles.sin(), angles.cos()], dim=-1))
        skip = self.encoder(image, time)
        hidden = self.down(skip)
        for block in self.middle:
            hidden = block(hidden, time)
        return self.output(self.decoder(torch.cat([self.up(hidden), skip], dim=1), time))

    def forward(self, images):
        """Noise-prediction training objective. Supply RGB images scaled to [-1, 1]."""
        step = torch.randint(len(self.betas), (images.shape[0],), device=images.device)
        noise = torch.randn_like(images)
        cumulative = self.cumulative[step, None, None, None]
        noisy = cumulative.sqrt() * images + (1 - cumulative).sqrt() * noise
        predicted = self.predict_noise(noisy, step)
        return {"predicted_noise": predicted, "loss": F.mse_loss(predicted, noise)}

    @torch.no_grad()
    def sample(self, count=1, *, generator=None):
        """Run the full reverse chain and return RGB tensors in [0, 1]."""
        image = torch.randn(count, 3, 32, 32, device=self.betas.device, generator=generator)
        for index in range(len(self.betas) - 1, -1, -1):
            step = torch.full((count,), index, device=image.device, dtype=torch.long)
            noise = self.predict_noise(image, step)
            cumulative = self.cumulative[index]
            clean = ((image - (1 - cumulative).sqrt() * noise) / cumulative.sqrt()).clamp(-1, 1)
            image = self.clean_weight[index] * clean + self.noisy_weight[index] * image
            if index:
                innovation = torch.randn(image.shape, device=image.device, generator=generator)
                image = image + self.variance[index].sqrt() * innovation
        return image.clamp(-1, 1).add(1).mul(0.5)


def build_model():
    return ImageDDPM()
