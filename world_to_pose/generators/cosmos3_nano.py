"""Native state-conditioned Nano video generation; actions come from Stitch."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from stitch.data.transforms.layouts import Cosmos3NanoLayout

from ..sample_schema import FutureImageGenerationResult, TemporalMetadata


class Cosmos3NanoAdapter:
    @staticmethod
    def image_layout():
        return Cosmos3NanoLayout()

    camera_order = ("wrist", "reference", "reference_2")

    def __init__(self, config):
        self.layout = self.image_layout()
        from cosmos_framework.scripts.action_policy_server_robolab import (
            RobolabPolicyService,
            RobolabServerArgs,
        )

        self.service = RobolabPolicyService(
            RobolabServerArgs(
                checkpoint_path=config["checkpoint_path"],
                output_dir=Path(config["output_dir"]),
                conditioning_fps=config["model_fps"],
                **config["sampling"],
            )
        )
        self.temporal = TemporalMetadata(
            config["model_fps"],
            config.get("latent_stride", 4),
        )

    def observation(self, sample):
        # Official service composes raw RGB views and applies its own resize.
        return {
            "observation/wrist_image_left": np.asarray(sample.images["wrist"]),
            "observation/exterior_image_1_left": np.asarray(sample.images["reference"]),
            "observation/exterior_image_2_left": np.asarray(
                sample.images["reference_2"]
            ),
            "observation/joint_position": sample.joint_positions,
            "observation/gripper_position": 1.0 - float(sample.gripper_opening[0]),
            "prompt": sample.instruction,
        }

    @torch.inference_mode()
    def generate(self, sample):
        inputs = self.service._build_sample(self.observation(sample))
        result = self.service._generate(inputs, self.service._next_seed())
        latent = result["vision"][0]
        video = self.service.model.decode(latent)[0]
        rgb = ((video.clamp(-1, 1) + 1) * 127.5).to(torch.uint8)
        rgb = rgb.permute(1, 2, 3, 0).cpu().numpy()
        views = [self.layout.split(Image.fromarray(frame)) for frame in rgb]
        frames = {name: [view[name] for view in views] for name in self.camera_order}
        return FutureImageGenerationResult(
            frames,
            self.temporal,
            latent,
            self.layout,
            self.camera_order,
            {
                "generator": "cosmos3_nano",
                "state_conditioning": self.service.cfg.use_state,
            },
        )
