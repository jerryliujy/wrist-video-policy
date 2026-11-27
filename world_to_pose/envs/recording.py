"""Save real observations, generated RGB images and predicted actions."""

from datetime import datetime
from pathlib import Path

import numpy as np


def save_images(root, real, generated):
    root = Path(root)
    real_dir = root / "real"
    real_dir.mkdir(parents=True)
    for name, image in real.items():
        image.save(real_dir / f"{name}.png")
    for name, images in generated.items():
        folder = root / "generated" / name
        folder.mkdir(parents=True)
        for index, image in enumerate(images):
            image.save(folder / f"{index:04d}.png")


def save_actions(root, result):
    np.savez(
        Path(root) / "actions.npz", actions=result.actions, action_fps=result.action_fps
    )


class RunRecorder:
    def __init__(self, config):
        self.root = Path(config["output_dir"]) / datetime.now().strftime(
            "server_%Y%m%d_%H%M%S_%f"
        )
        self.save_generation = config["save_generation"]
        self.index = 0

    def save(self, sample, result):
        root = self.root / f"request_{self.index:06d}"
        save_images(
            root,
            sample.images,
            result.video.frames if self.save_generation else {},
        )
        save_actions(root, result)
        self.index += 1
