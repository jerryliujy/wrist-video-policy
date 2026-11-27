"""InternData RGB windows selected by camera role and timestamp."""

import io
import json
import random
import numpy as np
import pyarrow.parquet as pq

from ..storage import video_frames, episode_rows
from ..transforms.images import pack_sample
from .base import EpisodeSource
from .reference import intern_head


def discover_intern_roots(store):
    tasks = [
        task
        for category in store.subdirs()
        for robot in store.subdirs(category)
        for task in store.subdirs(robot)
    ]
    roots = []
    pending = list(tasks)
    while pending:
        parent = pending.pop()
        children = store.subdirs(parent)
        if parent + "meta/" in children:
            roots.append(parent)
        else:
            pending.extend(
                child
                for child in children
                if child.rstrip("/").split("/")[-1] not in {"data", "videos", "meta"}
            )
    return sorted(roots)


class InternDataSource(EpisodeSource):
    def __init__(self, spec, **common):
        super().__init__(spec, **common)
        roots = spec.get("relative_roots")
        if roots is None:
            roots = discover_intern_roots(self.store)
        excluded = {r.rstrip("/") + "/" for r in spec.get("exclude_relative_roots", [])}
        for root in roots:
            root = root.rstrip("/") + "/"
            if root in excluded:
                continue
            info = json.loads(self.store.read(root + "meta/info.json"))
            stride = min(self.temporal_sampling.strides(int(info["fps"])))
            cameras = [
                (side, "images.rgb." + camera)
                for side, camera in (
                    ("wrist", "hand"),
                    ("left", "hand_left"),
                    ("right", "hand_right"),
                )
                if "images.rgb." + camera in info["features"]
            ]
            if not cameras:
                continue
            for meta in sorted(
                p
                for p in self.store.list(root + "meta/episodes/")
                if p.endswith(".parquet")
            ):
                for ep in episode_rows(self.store, meta):
                    if ep["length"] < 1 + (self.frames - 1) * stride:
                        continue
                    self.records.append(
                        dict(
                            identity=self.store.root + root + str(ep["episode_index"]),
                            root=root,
                            info=info,
                            episode=ep,
                            cameras=cameras,
                            stride=stride,
                        )
                    )
                    if self.max_episodes and len(self.records) >= self.max_episodes:
                        return

    def decode_record(self, record, rng):
        root, info, ep = (record[k] for k in ("root", "info", "episode"))
        path = root + info["data_path"].format(
            chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]
        )
        table = self.cached(
            path,
            lambda: pq.read_table(
                io.BytesIO(self.store.read(path)),
                columns=["index", "episode_index", "timestamp"],
            ),
        )
        offset = int(table["index"][0].as_py())
        windows = self.temporal_sampling.windows(
            int(ep["length"]), self.frames, int(info["fps"]), rng
        )
        if self.split == "train":
            rng.shuffle(windows)
        for start, stride in windows:
            indices = (
                int(ep["dataset_from_index"]) + start + np.arange(self.frames) * stride
            )
            rows = table.take(indices - offset).to_pylist()
            for side, video in record["cameras"]:
                video_path = root + info["video_path"].format(
                    video_key=video,
                    chunk_index=ep[f"videos/{video}/chunk_index"],
                    file_index=ep[f"videos/{video}/file_index"],
                )
                targets = (
                    np.asarray([row["timestamp"] for row in rows])
                    + ep[f"videos/{video}/from_timestamp"]
                )
                frames, _ = video_frames(
                    self.store.video_url(video_path), targets, int(info["fps"])
                )
                yield pack_sample(
                    frames, self.name, f"{record['identity']}:{side}:{start}"
                )


class InternWindowSource(InternDataSource):
    def decode_record(self, record, rng, **kwargs):
        planning = random.Random()
        planning.setstate(rng.getstate())
        strides = dict(
            self.temporal_sampling.windows(
                record["episode"]["length"],
                self.frames,
                record["info"]["fps"],
                planning,
            )
        )
        pending = {}
        last = None
        for item in super().decode_record(record, rng):
            _, side, start = item["seq_name"].rsplit(":", 2)
            start = int(start)
            if last is not None and start != last:
                yield (
                    pending,
                    (
                        intern_head(self, record, last, strides[last])
                        if self.include_reference
                        else None
                    ),
                )
                pending = {}
            pending["left" if side == "wrist" else side] = item
            last = start
        if pending:
            yield (
                pending,
                (
                    intern_head(self, record, last, strides[last])
                    if self.include_reference
                    else None
                ),
            )
