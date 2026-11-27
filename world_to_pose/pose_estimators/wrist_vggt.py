"""Original multi-source VGGT camera and gripper architecture."""

import torch
from torch import nn
from vggt.models.vggt import VGGT


class GripperHead(nn.Module):
    def __init__(self, dim_in=2048):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.LayerNorm(dim_in),
            nn.Linear(dim_in, dim_in // 2),
            nn.GELU(),
            nn.Linear(dim_in // 2, 1),
        )

    def forward(self, tokens):
        return self.predictor(tokens[-1][:, :, 0].float())


class WristVGGT(VGGT):
    def __init__(self):
        super().__init__(enable_depth=False, enable_point=False, enable_track=False)
        self.gripper_head = GripperHead()

    def forward(self, images):
        tokens, _ = self.aggregator(images)
        with torch.autocast(device_type=images.device.type, enabled=False):
            poses = self.camera_head(tokens)
            return {"pose_enc": poses[-1], "gripper_logits": self.gripper_head(tokens)}
