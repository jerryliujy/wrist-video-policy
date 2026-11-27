"""Frozen original-RGB wrist expert for the established distillation recipe."""

import torch
from torch import nn

from ..training.objectives import first_frame_w2c
from .pretrained import load_vggt


class WristExpert(nn.Module):
    def __init__(self, expert_checkpoint):
        super().__init__()
        self.model = load_vggt(expert_checkpoint)
        saved = torch.load(
            expert_checkpoint, map_location="cpu", mmap=True, weights_only=True
        )
        saved = saved.get("model", saved)
        state = {
            key.removeprefix("module.").removeprefix("gripper_head.predictor."): value
            for key, value in saved.items()
            if key.removeprefix("module.").startswith("gripper_head.predictor.")
        }
        hidden, width = state["1.weight"].shape
        self.gripper_head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.gripper_head.load_state_dict(state)
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, batch):
        images = batch["expert_window"]
        slots = batch["camera_slots"]
        batch_size, cameras = slots.shape
        times = batch["latent_slots"]
        target = images.new_zeros(batch_size, cameras, times, 4, 4)
        valid = torch.zeros(
            batch_size, cameras, times, device=images.device, dtype=torch.bool
        )
        grip = images.new_zeros(batch_size, times, 2)
        grip_valid = torch.zeros_like(grip, dtype=torch.bool)
        for b, c in ((slots == 1) | (slots == 2)).nonzero().tolist():
            # Run each available wrist independently at the latent timestamps.
            images = batch["expert_window"][
                b : b + 1, c, batch["anchor_indices"]
            ].float()
            aggregated, _ = self.model.aggregator(images)
            pose = self.model.camera_head(aggregated)[-1]
            target[b, c] = first_frame_w2c(pose, 1, images.shape[1])[0, 0]
            valid[b, c] = True
            arm = int(slots[b, c]) - 1
            grip[b, :, arm] = self.gripper_head(aggregated[-1][:, :, 0]).sigmoid()[
                0, :, 0
            ]
            grip_valid[b, :, arm] = True
        return target, valid, grip, grip_valid
