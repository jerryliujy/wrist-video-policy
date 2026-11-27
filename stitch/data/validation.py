"""Read fixed evaluation windows from a manifest."""

import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from .dataset import build_sources
from .filters import clip_key
from .sources.interndata import InternDataSource
from .sources.reference import intern_head
from .transforms.packing import WindowTransform
from .sampling import nearest_indices


class OneWindow:
    def __init__(self, record, stride):
        self.record, self.stride = record, stride

    def windows(self, *args):
        r = self.record
        return [(r["start"], r["sparse_stride"] // self.stride)]

    def timestamp_windows(self, *args):
        r = self.record
        return [(r["start"], r["sparse_step_ms"] / self.stride)]


class ManifestDataset(Dataset):
    def __init__(self, cfg, source_name, records):
        self.cfg = cfg
        self.stride = cfg["data"].get("latent_stride", 4)
        self.source_name = source_name
        self.records = records
        self.source = None
        self.transform = WindowTransform(cfg)

    def __len__(self):
        return len(self.records)

    def prepare(self):
        if self.source is not None:
            return
        # Indexing is deferred to the worker that will read this source.
        self.source = build_sources(self.cfg, source_name=self.source_name)[0]
        self.source.split = "val"
        if hasattr(self.source, "paired_clips"):
            self.clips = {
                tuple(clip_key(self.source, c)): c
                for arms in self.source.paired_clips.values()
                for c in arms.values()
            }
        else:
            self.index = {r["identity"]: r for r in self.source.records}

    def decode(self, index):
        self.prepare()
        r = self.records[index]
        source = self.source
        head = None
        if r["kind"] == "mixed":
            clip = self.clips[tuple(r["identity"])]
            stride = r["sparse_stride"] // self.stride
            item = source._decode(
                replace(clip, stride=stride), r["start"], random.Random(0)
            )
            head = (
                source.head_frames(clip, r["start"], stride)
                if source.include_reference
                else None
            )
        else:
            record = self.index[r["identity"]]
            source.temporal_sampling = OneWindow(r, self.stride)
            item = next(
                item
                for item in source.decode_record(record, random.Random(0))
                if r["kind"] == "rh20t"
                or item["seq_name"].rsplit(":", 2)[-2] == r["side"]
            )
            if isinstance(source, InternDataSource) and source.include_reference:
                head = intern_head(
                    source, record, r["start"], r["sparse_stride"] // self.stride
                )
        if r["kind"] == "rh20t":
            serial = source.wrist_cameras[record["config"]]
            timestamps = np.asarray(
                source.required_npy(record["path"] + f"cam_{serial}/timestamps.npy")[
                    "color"
                ]
            )
            actual = nearest_indices(
                timestamps,
                r["start"]
                + np.arange(self.cfg["data"]["teacher_frames"])
                * r["sparse_step_ms"]
                / self.stride,
            )
            if actual.tolist() != r["dense_indices"]:
                raise ValueError("RH20T fixed-window sensor timestamps changed")
        sample = self.transform({r["side"]: item}, head)
        sample["source"] = r["source"]
        sample["validation_id"] = r["id"]
        return sample

    def __getitem__(self, index):
        from .validation_reader import (
            ValidationImageError,
            ValidationReadError,
            error_summary,
        )

        try:
            return self.decode(index)
        except OSError as error:
            raise ValidationImageError(error_summary(error)) from None
        except Exception as error:
            raise ValidationReadError(
                f"Fixed validation source={self.source_name} id={self.records[index]['id']}: {error_summary(error)}"
            ) from None


def load_manifest(cfg):
    return json.loads(
        (Path(cfg["data"]["root"]) / cfg["data"]["validation_manifest"]).read_text()
    )
