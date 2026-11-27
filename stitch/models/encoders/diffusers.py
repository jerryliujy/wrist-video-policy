"""Adapter for Diffusers autoencoders and channel normalization."""

import torch
from torch import nn


class DiffusersTokenizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        import diffusers

        model_class = getattr(diffusers, config["model_class"])
        self.vae = model_class.from_pretrained(
            config["checkpoint"],
            subfolder=config["subfolder"],
            torch_dtype=torch.bfloat16,
        )
        self.vae.enable_tiling()
        self.register_buffer(
            "mean", torch.tensor(self.vae.config.latents_mean).reshape(1, -1, 1, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(self.vae.config.latents_std).reshape(1, -1, 1, 1, 1)
        )

    def forward(self, video):
        is_pixels = video.dtype == torch.uint8
        video = video.to(self.vae.dtype)
        video = video / 127.5 - 1 if is_pixels else video * 2 - 1
        latent = self.vae.encode(video).latent_dist.mode()
        return (
            (latent - self.mean.to(latent.dtype)) / self.std.to(latent.dtype)
        ).float()
