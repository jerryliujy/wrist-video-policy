"""Local LoRA for the student VGGT backbone; preserves dense weight keys."""

from __future__ import annotations

import math

from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Linear):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        nn.Module.__init__(self)
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.scaling = alpha / rank
        self.lora_dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.train(base.training)

    def forward(self, x):
        residual = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return F.linear(x, self.weight, self.bias) + residual * self.scaling


def inject_vggt_lora(vggt: nn.Module, config: dict) -> list[str]:
    names = []
    for prefix in config["module_prefixes"]:
        scope = vggt.get_submodule(prefix)
        matches = [
            (name, module)
            for name, module in scope.named_modules()
            if isinstance(module, nn.Linear)
            and any(name.endswith("." + target) for target in config["target_modules"])
        ]
        if not matches:
            raise ValueError(f"No LoRA targets under VGGT {prefix}")
        for name, module in matches:
            parent_name, _, attribute = name.rpartition(".")
            setattr(
                scope.get_submodule(parent_name),
                attribute,
                LoRALinear(
                    module,
                    int(config["rank"]),
                    float(config["alpha"]),
                    float(config["dropout"]),
                ),
            )
            names.append(prefix + "." + name)
    return names
