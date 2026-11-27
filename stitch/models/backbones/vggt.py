"""VGGT chopped at a DINO encoder block for VIST3A-style latent injection."""

from __future__ import annotations

import logging
from typing import List

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)


def _slice_expand_and_flatten(token: torch.Tensor, B: int, S: int) -> torch.Tensor:
    """Match VGGT aggregator ``slice_expand_and_flatten``."""
    query = token[:, 0:1, ...].expand(B, 1, *token.shape[2:])
    others = token[:, 1:, ...].expand(B, S - 1, *token.shape[2:])
    combined = torch.cat([query, others], dim=1)
    return combined.view(B * S, *combined.shape[2:])


class VGGTStitched(nn.Module):
    """Pretrained VGGT with early DINO blocks removed; accepts stitched patch maps.

    ``stitching_layer`` e.g. ``enc_blocks_2`` means features match the output of
    DINO block index 1 (1-based name), and remaining ``blocks[k:]`` are kept —
    same convention as VIST3A ``AnySplatStitched``.
    """

    def __init__(self, vggt: nn.Module, stitching_layer: str):
        super().__init__()
        self.stitching_layer = stitching_layer
        self.stitched_layer_index = int(stitching_layer.split("_")[-1])
        self.vggt = vggt
        self._chop_dino(self.stitched_layer_index)
        self.grad_checkpointing = True

    def _chop_dino(self, k: int) -> None:
        pe = self.vggt.aggregator.patch_embed
        # Remove RGB patch embed conv — latents replace it.
        pe.patch_embed = None
        for i in range(k):
            logger.info("removing DINO block %d", i)
            del pe.blocks[0]
        logger.info("DINO blocks remaining: %d", len(pe.blocks))

    def forward_dino_from_latent(
        self,
        latent: torch.Tensor,
        image_hw: tuple[int, int],
    ) -> torch.Tensor:
        """
        Args:
            latent: (B*S, C, Hp, Wp) stitched patch features (no cls/register).
            image_hw: (H, W) of the VGGT RGB resolution (for pos encoding).
        Returns:
            patch_tokens: (B*S, P, C) after remaining DINO blocks + norm.
        """
        pe = self.vggt.aggregator.patch_embed
        h, w = image_hw
        x = latent.flatten(2).transpose(1, 2)  # (BS, P, C)
        x = torch.cat([pe.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        x = x + pe.interpolate_pos_encoding(x, w, h)
        if pe.register_tokens is not None:
            x = torch.cat(
                (
                    x[:, :1],
                    pe.register_tokens.expand(x.shape[0], -1, -1),
                    x[:, 1:],
                ),
                dim=1,
            )
        for blk in pe.blocks:
            if self.grad_checkpointing and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        x = pe.norm(x)
        return x[:, pe.num_register_tokens + 1 :]

    def forward_aggregator_from_patches(
        self,
        patch_tokens: torch.Tensor,
        B: int,
        S: int,
        image_hw: tuple[int, int],
    ) -> tuple[List[torch.Tensor], int]:
        """Run VGGT alternating attention from DINO patch tokens."""
        agg = self.vggt.aggregator
        h, w = image_hw
        device = patch_tokens.device
        _, p, c = patch_tokens.shape
        camera_token = _slice_expand_and_flatten(agg.camera_token, B, S)
        register_token = _slice_expand_and_flatten(agg.register_token, B, S)
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)

        pos = None
        if agg.rope is not None:
            pos = agg.position_getter(
                B * S, h // agg.patch_size, w // agg.patch_size, device=device
            )
            if agg.patch_start_idx > 0:
                pos = pos + 1
                pos_special = torch.zeros(
                    B * S, agg.patch_start_idx, 2, device=device, dtype=pos.dtype
                )
                pos = torch.cat([pos_special, pos], dim=1)

        _, p, c = tokens.shape
        frame_idx = 0
        global_idx = 0
        output_list: List[torch.Tensor] = []
        for _ in range(agg.aa_block_num):
            for attn_type in agg.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = (
                        agg._process_frame_attention(
                            tokens, B, S, p, c, frame_idx, pos=pos
                        )
                    )
                elif attn_type == "global":
                    tokens, global_idx, global_intermediates = (
                        agg._process_global_attention(
                            tokens, B, S, p, c, global_idx, pos=pos
                        )
                    )
                else:
                    raise ValueError(attn_type)
            for i in range(len(frame_intermediates)):
                output_list.append(
                    torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                )
        return output_list, agg.patch_start_idx

    def forward(
        self,
        latent: torch.Tensor,
        images: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            latent: (B, S, C, Hp, Wp) stitched features.
            images: (B, S, 3, H, W) in [0,1] — used by DPT heads / size.
        """
        if images.ndim == 4:
            images = images.unsqueeze(0)
        b, s, _, h, w = images.shape
        z = latent.reshape(b * s, latent.shape[2], latent.shape[3], latent.shape[4])
        patch_tokens = self.forward_dino_from_latent(z, (h, w))
        aggregated, patch_start = self.forward_aggregator_from_patches(
            patch_tokens, b, s, (h, w)
        )

        out: dict[str, torch.Tensor] = {
            "aggregated": aggregated,
            "patch_start_idx": patch_start,
            "cam_tokens": aggregated[-1][:, :, 0],
        }
        with torch.autocast(device_type=images.device.type, enabled=False):
            pose_list = self.vggt.camera_head(aggregated)
            out["pose_enc"] = pose_list[-1]
            out["pose_enc_list"] = pose_list
        return out
