"""Training, probe and validation use the same multi-source data path."""

import os

import torch
from torch.utils.data import DataLoader

from .collate import WindowCollator
from .dataset import MultiSourceDataset
from .validation import ManifestDataset, load_manifest
from .validation_reader import IsolatedValidationLoader


def init_worker(worker_id):
    torch.set_num_threads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


class DataModule:
    def __init__(self, cfg, rank=0, world_size=1):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size

    def loader(self, dataset, *, validation=False):
        data = self.cfg["data"]
        if validation and data["skip_image_errors"]:
            return IsolatedValidationLoader(
                dataset,
                range(self.rank, len(dataset), self.world_size),
                self.cfg["train"]["batch_size"],
                WindowCollator(self.cfg["data"].get("latent_stride", 4)),
            )
        workers = data["validation_workers"] if validation else data["num_workers"]
        options = dict(
            batch_size=self.cfg["train"]["batch_size"],
            num_workers=workers,
            pin_memory=data["pin_memory"],
            collate_fn=WindowCollator(self.cfg["data"].get("latent_stride", 4)),
        )
        if workers:
            options.update(
                worker_init_fn=init_worker,
                prefetch_factor=data["prefetch_factor"],
                multiprocessing_context="forkserver",
            )
        if validation:
            options["sampler"] = range(self.rank, len(dataset), self.world_size)
        return DataLoader(dataset, **options)

    def train_dataloader(self):
        self.train_dataset = MultiSourceDataset.from_config(
            self.cfg, self.rank, self.world_size
        )
        return self.loader(self.train_dataset)

    def validation_dataloaders(self):
        self.plan = load_manifest(self.cfg)
        return {
            name: self.loader(ManifestDataset(self.cfg, name, rows), validation=True)
            for name, rows in self.plan["sources"].items()
        }

    def set_epoch(self, epoch):
        self.train_dataset.set_epoch(epoch)
