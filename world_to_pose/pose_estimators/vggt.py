"""RGB pose baseline using an installed VGGT package and an explicit checkpoint."""

import cv2

import numpy as np
import torch
import torch.nn.functional as F

from ..sample_schema import SamplePoseOutput


def prepare_images(video, camera_order, indices, size):
    """Original VGGT 50k preprocessing: INTER_AREA, then patch padding."""
    height, width = size
    frames = []
    for name in camera_order:
        for index in indices:
            image = cv2.resize(
                np.asarray(video.frames[name][index].convert("RGB")),
                (width, height),
                interpolation=cv2.INTER_AREA,
            )
            pixels = np.asarray(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(pixels).permute(2, 0, 1)
            frames.append(F.pad(tensor, (0, -width % 14, 0, -height % 14)))
    return torch.stack(frames)[None]


class VGGTAdapter:
    def __init__(self, config, *, model=None):
        self.config = config
        if model is None:
            from .wrist_vggt import WristVGGT

            model = WristVGGT()
            state = torch.load(
                config["checkpoint_path"],
                map_location="cpu",
                mmap=True,
                weights_only=False,
            )
            state = state.get("model", state)
            state = {
                k.removeprefix("module."): v
                for k, v in state.items()
                if k.removeprefix("module.").startswith(
                    ("aggregator.", "camera_head.", "gripper_head.")
                )
            }
            model.load_state_dict(state, strict=True)
        self.model = model.eval().requires_grad_(False).to(config["device"])

    def frame_stride(self, temporal):
        return self.config["frame_stride"]

    @torch.inference_mode()
    def estimate(self, video):
        from stitch.geometry import pose_encoding_to_camera

        cfg = self.config
        indices = list(range(0, video.frame_count, self.frame_stride(video.temporal)))
        order = tuple(cfg["camera_order"])
        images = prepare_images(video, order, indices, cfg["image_size"]).to(
            cfg["device"]
        )
        images = images.reshape(len(order), len(indices), *images.shape[2:])
        device = torch.device(cfg["device"])
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            output = self.model(images)
        poses = pose_encoding_to_camera(output["pose_enc"].float())
        poses = poses.reshape(len(order), len(indices), 4, 4).transpose(0, 1)
        openings = (
            output["gripper_logits"]
            .float()
            .sigmoid()
            .reshape(len(order), len(indices))
            .transpose(0, 1)
        )
        return SamplePoseOutput(
            poses.cpu().numpy(), indices, openings.cpu().numpy(), order
        )
