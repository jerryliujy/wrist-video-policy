"""Trainable latent readout, with the original Stitch parameter names."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .backbones.vggt import VGGTStitched
from .connections.convolution import StitchConv2d


@dataclass
class StitchConfig:
    latent_channels: int = 16
    image_size: tuple[int, int] = (224, 280)
    stitching_layer: str = "enc_blocks_2"
    convolution: str = "conv2d_k1_o1024_s1_p0"
    gripper_hidden_dim: int | None = None
    gripper_activation: str = "sigmoid"
    lora: dict | None = None


class StitchModel(nn.Module):
    """Latents → DINO injection → VGGT camera head and wrist gripper head.

    The video generator owns the VAE. This model consumes its latents directly,
    so inference never loads a second VAE or decodes RGB merely to re-encode it.
    """

    def __init__(self, config: StitchConfig, *, vggt=None):
        super().__init__()
        self.config = config
        if vggt is None:
            from vggt.models.vggt import VGGT

            vggt = VGGT(enable_depth=False, enable_point=False, enable_track=False)
        self.stitched = VGGTStitched(vggt, config.stitching_layer)
        self.stitch = StitchConv2d(config.latent_channels, config.convolution)
        dimension = vggt.camera_head.token_norm.weight.numel()
        if config.gripper_hidden_dim is None:
            self.gripper_head = nn.Sequential(
                nn.LayerNorm(dimension), nn.Linear(dimension, 1)
            )
        else:
            self.gripper_head = nn.Sequential(
                nn.LayerNorm(dimension),
                nn.Linear(dimension, config.gripper_hidden_dim),
                nn.GELU(),
                nn.Linear(config.gripper_hidden_dim, 1),
            )
        if config.lora is not None:
            from .lora import inject_vggt_lora

            inject_vggt_lora(vggt, config.lora)

    def forward(
        self, latent, *, camera_slots, num_times, return_stages=False, noise_sigma=0.0
    ):
        """latent: [B,C*T,Z,H,W], camera-major; slots 0=reference, 1/2=wrists."""
        batch, views, channels, height, width = latent.shape
        cameras = views // num_times
        slots = torch.as_tensor(camera_slots, device=latent.device).expand(
            batch, cameras
        )
        image_h, image_w = self.config.image_size
        grid = (image_h // 14, image_w // 14)
        z = latent.reshape(batch * views, channels, height, width)
        if z.shape[-2:] != grid:
            z = F.interpolate(z.float(), grid, mode="bilinear", align_corners=True).to(
                z.dtype
            )
        if self.training and noise_sigma > 0:
            epsilon = torch.randn(z.shape, device=z.device, dtype=torch.float32)
            sigma = torch.rand(z.shape[0], 1, 1, 1, device=z.device) * noise_sigma
            z = ((1 - sigma) * z.float() + sigma * epsilon).to(z.dtype)
        features = self.stitch(z).reshape(batch, views, -1, *grid)
        images = latent.new_zeros(batch, views, 3, image_h, image_w)
        output = self.stitched(features, images)
        tokens = output["cam_tokens"].reshape(batch, cameras, num_times, -1)
        per_camera = self.gripper_head(tokens).squeeze(-1)
        logits = torch.stack(
            [(per_camera * (slots == slot)[..., None]).sum(dim=1) for slot in (1, 2)],
            dim=-1,
        )
        if return_stages:
            return {
                "pose_enc": output["pose_enc"],
                "pose_enc_list": output["pose_enc_list"],
                "gripper_logits": logits,
            }
        return output["pose_enc"], logits


class GripperOnlyStitch(StitchModel):
    def train(self, mode=True):
        super().train(False)
        self.training = mode
        self.gripper_head.train(mode)
        return self
