"""Pretrained DINO block features at the exact Stitch injection boundary."""

import torch

from ..data.transforms.images import letterbox_to


def extract_block_features(
    vggt, images: torch.Tensor, vggt_hw: tuple[int, int], max_blocks: int, callback
) -> int:
    """Run the current checkpoint once and stream each DINO block map to callback."""
    n, t, channels, height, width = images.shape
    flat = images.reshape(n * t, channels, height, width)
    flat = letterbox_to(flat, *vggt_hw)
    aggregator = vggt.aggregator
    patch_embed = aggregator.patch_embed
    mean = aggregator._resnet_mean.to(device=flat.device, dtype=flat.dtype)
    std = aggregator._resnet_std.to(device=flat.device, dtype=flat.dtype)
    tokens = patch_embed.prepare_tokens_with_masks(
        (flat - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
    )
    grid_h, grid_w = vggt_hw[0] // 14, vggt_hw[1] // 14
    count = min(max_blocks, len(patch_embed.blocks))
    for index, block in enumerate(patch_embed.blocks[:count], start=1):
        tokens = block(tokens)
        patches = tokens[:, patch_embed.num_register_tokens + 1 :]
        features = (
            patches.reshape(n * t, grid_h, grid_w, -1).permute(0, 3, 1, 2).contiguous()
        )
        callback(index, features)
    return count
