"""Optimizer groups and schedules, measured in optimizer updates."""

import math

import torch


def build_optimizer(model, settings):
    parameters = [p for p in model.parameters() if p.requires_grad]
    lr = float(settings["lr"])
    if "aggregator_lr_scale" not in settings:
        # Preserve the historical single-group optimizer/checkpoint layout.
        return torch.optim.AdamW(
            parameters, lr=lr, weight_decay=settings.get("weight_decay", 0.0)
        )
    backbone = model.stitched.vggt.aggregator.parameters()
    aggregator_ids = {id(p) for p in backbone}
    groups = []
    for name, selected, scale in [
        (
            "aggregator",
            [p for p in parameters if id(p) in aggregator_ids],
            settings["aggregator_lr_scale"],
        ),
        ("stitch_heads", [p for p in parameters if id(p) not in aggregator_ids], 1.0),
    ]:
        if selected:
            groups.append(
                dict(params=selected, name=name, lr=lr * scale, lr_scale=scale)
            )
    return torch.optim.AdamW(groups, lr=lr, weight_decay=settings["weight_decay"])


def learning_rate(step, total, base, warmup_steps=None, min_lr_ratio=None):
    warmup = min(100, max(1, total // 20)) if warmup_steps is None else warmup_steps
    if step < warmup:
        return base * (step + 1) / warmup
    position = min(1.0, (step - warmup) / max(1, total - warmup))
    minimum = 1e-6 if min_lr_ratio is None else base * min_lr_ratio
    return minimum + 0.5 * (base - minimum) * (1 + math.cos(math.pi * position))


def set_learning_rate(optimizer, step, total, settings):
    lr = learning_rate(
        step,
        total,
        settings["lr"],
        settings.get("warmup_steps"),
        settings.get("min_lr_ratio"),
    )
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)
    return lr
