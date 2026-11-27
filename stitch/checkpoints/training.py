"""Complete checkpoint directories: model, optimizer, step and run identity."""

import json
from pathlib import Path

import torch

from .weights import load_weights


class CheckpointStore:
    def __init__(self, output):
        self.output = Path(output)
        self.directory = self.output / "checkpoints"

    def latest(self):
        candidates = [
            p
            for p in self.directory.iterdir()
            if p.name.isdigit()
            and all(
                (p / name).is_file()
                for name in ("model.pt", "optimizer.pt", "meta.json")
            )
        ]
        return max(candidates, key=lambda p: int(p.name))

    def save(self, model, optimizer, step, run_id=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        pending = self.directory / f"{step}.tmp"
        pending.mkdir(exist_ok=True)
        torch.save(model.state_dict(), pending / "model.pt")
        torch.save(optimizer.state_dict(), pending / "optimizer.pt")
        (pending / "meta.json").write_text(
            json.dumps({"step": step, "wandb_run_id": run_id})
        )
        pending.rename(self.directory / str(step))

    def restore(self, model, optimizer, checkpoint=None):
        directory = Path(checkpoint) if checkpoint else self.latest()
        load_weights(model, directory / "model.pt")
        optimizer.load_state_dict(
            torch.load(
                directory / "optimizer.pt", map_location="cpu", weights_only=True
            )
        )
        return json.loads((directory / "meta.json").read_text())["step"]
