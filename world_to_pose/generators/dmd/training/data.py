"""Prepare once from a train-only JSONL of synchronized RGB observations."""

import json
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from torch.utils._pytree import tree_map_only


def move(tree, device):
    return tree_map_only(torch.Tensor, lambda t: t.detach().to(device), tree)


@torch.inference_mode()
def prepare(adapter, name, manifest, root, device):
    root.mkdir(parents=True, exist_ok=False)
    encoder = adapter.make_encoder(device)
    with manifest.open() as rows:
        files = []
        for row in rows:
            obs = json.loads(row)
            images = {
                k: Image.open(manifest.parent / p).convert("RGB")
                for k, p in obs["images"].items()
            }
            filename = f"{len(files):08d}.pt"
            torch.save(move(encoder(images, obs["prompt"]), "cpu"), root / filename)
            files.append(filename)
    (root / "index.json").write_text(json.dumps({"adapter": name, "files": files}))


class Conditions(Dataset):
    def __init__(self, root, name):
        self.root = Path(root)
        index = json.loads((self.root / "index.json").read_text())
        self.files = index["files"]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        return torch.load(
            self.root / self.files[index], map_location="cpu", weights_only=True
        )
