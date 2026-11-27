"""Source RGB preparation; center crops and expert resize stay distinct."""

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class ExpertRGBPreprocessor:
    """Resize original RGB once, then replicate-pad to the VGGT patch grid."""

    def __init__(self, size_hw, resize_mode="stretch_area", patch_size=14):
        self.height, self.width = map(int, size_hw)
        self.patch_size = int(patch_size)

    def __call__(self, images):
        rgb = images.detach().permute(0, 2, 3, 1).numpy()
        rgb = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        resized = np.stack(
            [
                cv2.resize(
                    frame, (self.width, self.height), interpolation=cv2.INTER_AREA
                )
                for frame in rgb
            ]
        )
        result = torch.from_numpy(resized).permute(0, 3, 1, 2).float().div_(255)
        return F.pad(
            result,
            (0, (-self.width) % self.patch_size, 0, (-self.height) % self.patch_size),
            mode="replicate",
        )


class CenterCropResize:
    def resize(self, images, size_hw):
        height, width = size_hw
        h, w = images.shape[-2:]
        if (h, w) == (height, width):
            return images
        scale = max(height / h, width / w)
        nh, nw = math.ceil(h * scale), math.ceil(w * scale)
        x = F.interpolate(images, (nh, nw), mode="bilinear", align_corners=False)
        top, left = (nh - height) // 2, (nw - width) // 2
        return x[..., top : top + height, left : left + width].contiguous()


def pack_sample(frames, source, identity):
    return {"native_images": frames, "dataset_name": source, "seq_name": identity}


def letterbox_to(
    images: torch.Tensor,
    height: int,
    width: int,
    *,
    fill: float = 0.0,
) -> torch.Tensor:
    """Keep aspect ratio; pad with ``fill`` (VGGT official is pad/crop, not stretch)."""
    if images.ndim != 4:
        raise ValueError(f"expected NCHW, got {tuple(images.shape)}")
    _, _, h, w = images.shape
    if h == height and w == width:
        return images
    scale = min(height / h, width / w)
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    nh = min(nh, height)
    nw = min(nw, width)
    x = F.interpolate(images, size=(nh, nw), mode="bilinear", align_corners=False)
    pad_h = height - nh
    pad_w = width - nw
    top = pad_h // 2
    left = pad_w // 2
    return F.pad(x, (left, pad_w - left, top, pad_h - top), value=fill)
