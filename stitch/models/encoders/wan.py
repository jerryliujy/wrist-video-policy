"""Adapter for native Wan VAE weights and channel normalization."""

import torch
from torch import nn


class NativeWanTokenizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        from vpp2.models.wan21_14b.wan_video_vae import WanVideoVAE

        self.vae = WanVideoVAE().float()
        state = torch.load(
            config["checkpoint"], map_location="cpu", mmap=True, weights_only=True
        )
        self.vae.load_state_dict(
            self.vae.state_dict_converter().from_civitai(state), strict=True
        )

    def forward(self, video):
        device = video.device
        video = video.float() / 255 if video.dtype == torch.uint8 else video
        video = video * 2 - 1
        self.vae.scale = [x.to(device) for x in self.vae.scale]
        with torch.autocast(device.type, enabled=False):
            return self.vae.encode(video.float(), device)
