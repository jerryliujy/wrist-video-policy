"""Save real observations, generated RGB images and predicted actions."""

from datetime import datetime
from pathlib import Path

import json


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
    record = {
        "actions": result.actions.tolist(),
        "action_fps": float(result.action_fps),
    }
    (Path(root) / "actions.json").write_text(json.dumps(record, indent=2) + "\n")


class RunRecorder:
    def __init__(self, config):
        self.root = Path(config["output_dir"]) / datetime.now().strftime(
            "server_%Y%m%d_%H%M%S_%f"
        )
        self.save_generation = config["save_generation"]

    def new_episode(self):
        name = datetime.now().strftime("episode_%Y%m%d_%H%M%S_%f")
        return EpisodeRecorder(self.root / name, self.save_generation)


class EpisodeRecorder:
    def __init__(self, root, save_generation):
        self.root = root
        self.save_generation = save_generation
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
