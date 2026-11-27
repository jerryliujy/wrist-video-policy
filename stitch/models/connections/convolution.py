"""Conv2d stitching layer: Video VAE latents → VGGT DINO patch features.

Follows VIST3A ``fit_conv3d_streaming``, simplified to Conv2d for multi-view
(per-frame) stitching onto spatial latents.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class Conv2dStitchConfig:
    """Parse strings like ``conv2d_k3_o1024_s1_p1``."""

    kernel_size: int = 1
    out_channels: int = 1024
    stride: int = 1
    padding: int = 0

    @classmethod
    def parse(cls, s: str) -> "Conv2dStitchConfig":
        # defaults
        cfg = cls()
        for part in s.lower().replace("-", "_").split("_"):
            if part.startswith("k") and part[1:].isdigit():
                cfg.kernel_size = int(part[1:])
            elif part.startswith("o") and part[1:].isdigit():
                cfg.out_channels = int(part[1:])
            elif part.startswith("s") and part[1:].isdigit():
                cfg.stride = int(part[1:])
            elif part.startswith("p") and part[1:].isdigit():
                cfg.padding = int(part[1:])
        return cfg

    def build(self, in_channels: int) -> nn.Conv2d:
        return nn.Conv2d(
            in_channels,
            self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            bias=True,
        )


class StitchConv2d(nn.Module):
    def __init__(
        self, in_channels: int, cfg: Conv2dStitchConfig | str = "conv2d_k1_o1024_s1_p0"
    ):
        super().__init__()
        if isinstance(cfg, str):
            cfg = Conv2dStitchConfig.parse(cfg)
        self.cfg = cfg
        self.conv = cfg.build(in_channels)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (N, C_in, H, W) → (N, C_out, H', W')."""
        return self.conv(z.to(dtype=self.conv.weight.dtype))
