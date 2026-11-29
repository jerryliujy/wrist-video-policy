"""Object-oriented multi-source training stream with one shared window transform."""

import json
from collections import defaultdict
from pathlib import Path

import yaml
from torch.utils.data import IterableDataset

from .filters import EpisodeHoldout
from .sampling import DenseWindowSampling
from .sources.agibot import AgiBotSource
from .sources.behavior import BehaviorSource
from .sources.droid import DroidSource
from .sources.interndata import InternDataSource, InternWindowSource
from .sources.rh20t import RH20TSource, RH20TWindowSource
from .transforms.packing import WindowTransform

SOURCE_TYPES = {
    "agibot": AgiBotSource,
    "droid": DroidSource,
    "behavior": BehaviorSource,
    "interndata": InternDataSource,
    "rh20t": RH20TSource,
}
DEFAULT_SOURCE_CONFIG = (
    Path(__file__).resolve().parents[2] / "configs" / "stitch" / "data" / "sources.yaml"
)


def read_source_config(cfg):
    settings = yaml.safe_load(
        Path(cfg["data"].get("source_config", DEFAULT_SOURCE_CONFIG)).read_text()
    )["dataset"]
    root = Path(cfg["data"]["root"])
    for spec in settings["sources"]:
        for key in ("root",):
            if key in spec and not str(spec[key]).startswith(("/", "s3://")):
                spec[key] = str(root / spec[key])
    return settings


def build_sources(cfg, rank=0, world_size=1, *, paired=False, source_name=None):
    data = read_source_config(cfg)
    dense = DenseWindowSampling(
        {
            **cfg["data"]["temporal_sampling"],
            "anchor_stride": cfg["data"].get("latent_stride", 4),
        },
        cfg["data"]["teacher_frames"],
    )
    common = dict(
        split="train",
        target_fps=cfg["data"]["target_fps"],
        frames_per_sample=cfg["data"]["teacher_frames"],
        image_size=[cfg["data"]["image_width"], cfg["data"]["image_height"]],
        seed=cfg["train"]["seed"],
        rank=rank,
        world_size=world_size,
        repeat=cfg["data"].get("repeat_groups", True),
        temporal_sampling=dense.indexing_config,
        max_episodes_per_source=cfg["data"].get("max_episodes_per_source"),
    )
    groups = defaultdict(list)
    for spec in data["sources"]:
        if source_name is None or spec["name"] == source_name:
            groups[spec["group"]].append(spec)
    sources = []
    for group, specs in groups.items():
        types = (
            {
                **SOURCE_TYPES,
                "interndata": InternWindowSource,
                "rh20t": RH20TWindowSource,
            }
            if paired
            else SOURCE_TYPES
        )
        cls = types[group]
        source = (
            cls(sources=specs, **common)
            if group in {"agibot", "droid", "behavior"}
            else cls(specs[0], **common)
        )
        source.temporal_sampling = dense
        source.include_reference = cfg["data"]["include_reference"]
        sources.append(source)
    return sources


class MultiSourceDataset(IterableDataset):
    def __init__(self, sources, transform, holdout):
        self.sources = sources
        self.transform = transform
        for source in sources:
            EpisodeHoldout(holdout).apply(source)

    @classmethod
    def from_config(cls, cfg, rank=0, world_size=1):
        sources = build_sources(cfg, rank, world_size, paired=True)
        plan = json.loads(
            (Path(cfg["data"]["root"]) / cfg["data"]["validation_manifest"]).read_text()
        )
        return cls(sources, WindowTransform(cfg), plan)

    def set_epoch(self, epoch):
        for source in self.sources:
            source.set_epoch(epoch)

    def __iter__(self):
        streams = [iter(source) for source in self.sources]
        while streams:
            active = []
            for stream in streams:
                try:
                    wrists, head = next(stream)
                    yield self.transform(wrists, head)
                    active.append(stream)
                except StopIteration:
                    pass
            streams = active
