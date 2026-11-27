"""Original streaming ridge fit: same sufficient statistics and mean-residual bias."""

import torch
import torch.nn.functional as F

from ..models.connections.convolution import Conv2dStitchConfig, StitchConv2d


class RidgeStats:
    """Streaming sufficient statistics for the ridge fit used by StitchConv2d."""

    def __init__(self, conv: torch.nn.Conv2d):
        self.kernel = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.in_channels = conv.in_channels
        self.in_features = conv.in_channels * self.kernel[0] * self.kernel[1]
        self.out_features = conv.out_channels
        dtype = torch.float64
        self.xtx = torch.zeros(self.in_features, self.in_features, dtype=dtype)
        self.xty = torch.zeros(self.in_features, self.out_features, dtype=dtype)
        self.xsum = torch.zeros(self.in_features, dtype=dtype)
        self.ysum = torch.zeros(self.out_features, dtype=dtype)
        self.y2 = torch.zeros((), dtype=dtype)
        self.rows = 0

    @torch.no_grad()
    def update(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        row_limit: int,
        generator: torch.Generator,
    ) -> None:
        z = z.detach().to(device="cpu", dtype=torch.float32)
        y = y.detach().to(device="cpu", dtype=torch.float32)
        # Match model.forward: resize latent to the student token grid BEFORE
        # Stitch, rather than fitting on a different native VAE grid.
        if z.shape[-2:] != y.shape[-2:]:
            z = F.interpolate(z, size=y.shape[-2:], mode="bilinear", align_corners=True)
        x = F.unfold(
            z, kernel_size=self.kernel, padding=self.padding, stride=self.stride
        )
        out_h = (z.shape[-2] + 2 * self.padding[0] - self.kernel[0]) // self.stride[
            0
        ] + 1
        out_w = (z.shape[-1] + 2 * self.padding[1] - self.kernel[1]) // self.stride[
            1
        ] + 1
        if y.shape[-2:] != (out_h, out_w):
            y = F.interpolate(
                y, size=(out_h, out_w), mode="bilinear", align_corners=True
            )
        x = x.permute(0, 2, 1).reshape(-1, self.in_features)
        y = y.permute(0, 2, 3, 1).reshape(-1, self.out_features)
        if x.shape[0] > row_limit:
            indices = torch.randperm(x.shape[0], generator=generator)[:row_limit]
            x, y = x[indices], y[indices]
        x = x.to(torch.float64)
        y = y.to(torch.float64)
        self.xtx.add_(x.T @ x)
        self.xty.add_(x.T @ y)
        self.xsum.add_(x.sum(0))
        self.ysum.add_(y.sum(0))
        self.y2.add_(y.square().sum())
        self.rows += x.shape[0]

    @torch.no_grad()
    def solve(
        self, in_channels: int, cfg: Conv2dStitchConfig, ridge: float
    ) -> tuple[StitchConv2d, float]:
        if self.rows == 0:
            raise RuntimeError("no paired latent/feature rows collected")
        system = self.xtx.clone()
        system.diagonal().add_(ridge)
        weights = torch.linalg.solve(system, self.xty)
        bias = (self.ysum - self.xsum @ weights) / self.rows
        # SSE after fitting the same mean-residual bias as fit_conv2d_ridge.
        sse = (
            (weights * (self.xtx @ weights)).sum()
            - 2 * (weights * self.xty).sum()
            + self.y2
        )
        sse -= self.rows * bias.square().sum()
        mse = float((sse.clamp_min(0) / (self.rows * self.out_features)).item())
        stitch = StitchConv2d(in_channels, cfg)
        stitch.conv.weight.copy_(
            weights.T.reshape(self.out_features, in_channels, *self.kernel).to(
                stitch.conv.weight.dtype
            )
        )
        stitch.conv.bias.copy_(bias.to(stitch.conv.bias.dtype))
        return stitch, mse
