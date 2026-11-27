"""Frozen encoder for uint8 RGB or float [0, 1] video inputs."""

import torch
from torch import nn


class FrozenVideoEncoder(nn.Module):
    def __init__(self, tokenizer, layout):
        super().__init__()
        self.tokenizer = tokenizer.eval().requires_grad_(False)
        self.layout = layout

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, batch):
        return self.layout.encode(batch, self.tokenizer)
