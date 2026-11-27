"""Assemble camera windows and expert inputs independently of the video model."""

import numpy as np
import torch

from .images import ExpertRGBPreprocessor
from world_to_pose.generators import build_image_layout

CAMERA_NAMES = {"left": "wrist", "right": "wrist_2", "wrist": "wrist"}
CAMERA_SLOTS = {"reference": 0, "reference_2": 0, "wrist": 1, "wrist_2": 2}


class WindowTransform:
    def __init__(self, cfg):
        self.layout = build_image_layout(cfg["generator"])
        self.expert = ExpertRGBPreprocessor(cfg["model"]["teacher_image_size_hw"])

    def __call__(self, wrists, head=None):
        first = next(iter(wrists.values()))
        times = len(first["native_images"])
        references = head if isinstance(head, tuple) else (head, None)
        streams = dict(zip(("reference", "reference_2"), references))
        streams.update(
            {CAMERA_NAMES[side]: item["native_images"] for side, item in wrists.items()}
        )
        expert = torch.zeros(
            len(self.layout.cameras),
            times,
            3,
            self.expert.height + (-self.expert.height) % self.expert.patch_size,
            self.expert.width + (-self.expert.width) % self.expert.patch_size,
        )
        slots = []
        for i, name in enumerate(self.layout.cameras):
            frames = streams.get(name)
            slots.append(
                CAMERA_SLOTS[name]
                if frames is not None or CAMERA_SLOTS[name] == 0
                else -1
            )
            if frames is not None and CAMERA_SLOTS[name] > 0:
                native = (
                    torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255
                )
                expert[i] = self.expert(native)
        return dict(
            image=expert.flatten(0, 1),
            expert_window=expert,
            video_window=self.layout.prepare(streams, times),
            camera_slots=torch.tensor(slots),
            num_cameras=len(slots),
            source=first["dataset_name"],
        )
