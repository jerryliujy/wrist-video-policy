"""LeRobot v3 indexing and synchronized paired-wrist windows."""

import io
import json
import logging
import random
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, replace

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset, get_worker_info

from ..storage import Store, episode_rows, video_frames
from ..transforms.images import pack_sample

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Clip:
    source: str
    group: str
    store_index: int
    episode: int
    side: str
    row: dict
    data_path: str
    video_path: str
    fps: int
    stride: int
    video_key: str
    global_videos: tuple[tuple[str, str, float], ...] = ()


def global_video_candidates(
    info: dict, row: dict, keys: tuple[str, ...]
) -> tuple[tuple[str, str, float], ...]:
    """Resolve available episode videos; never invent a missing global view."""
    candidates = []
    for key in keys:
        prefix = f"videos/{key}/"
        fields = (
            row.get(prefix + field)
            for field in ("chunk_index", "file_index", "from_timestamp")
        )
        chunk, file, timestamp = fields
        if any(value is None for value in (chunk, file, timestamp)):
            continue
        path = info["video_path"].format(
            video_key=key,
            chunk_index=int(chunk),
            file_index=int(file),
        )
        candidates.append((key, path, float(timestamp)))
    return tuple(candidates)


class LeRobotSource(IterableDataset, ABC):
    """One source schema; DROID success/failure specs share this group's stream."""

    def __init__(
        self,
        sources,
        *,
        split,
        target_fps,
        frames_per_sample,
        image_size,
        seed=42,
        rank=0,
        world_size=1,
        repeat=False,
        temporal_sampling=None,
        max_episodes_per_source=None,
    ):
        from ..sampling import WristTemporalSampling

        self.frames_per_sample = frames_per_sample
        self.width, self.height = image_size
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.repeat, self.split, self.epoch = repeat, split, 0
        self.temporal_sampling = (
            WristTemporalSampling(temporal_sampling) if temporal_sampling else None
        )
        self.specs = {s["name"]: s for s in sources}
        self.stores, self.clips, self.infos = [], [], []
        self._table_cache = OrderedDict()
        for spec in sources:
            accepted = 0
            for root in self.roots(spec):
                store = Store(
                    root,
                    endpoint_url=spec.get("endpoint_url"),
                    profile=spec.get("profile"),
                )
                store_index = len(self.stores)
                self.stores.append(store)
                info = json.loads(store.read("meta/info.json"))
                self.infos.append(info)
                fps = int(info["fps"])
                stride = (
                    min(self.temporal_sampling.strides(fps))
                    if self.temporal_sampling
                    else fps // target_fps
                )
                for path in sorted(
                    p for p in store.list("meta/episodes/") if p.endswith(".parquet")
                ):
                    for row in episode_rows(store, path):
                        episode = int(row["episode_index"])
                        if episode in spec.get("exclude_episodes", []):
                            continue
                        if row["length"] < 1 + (frames_per_sample - 1) * stride:
                            continue
                        sides = self.sides(info)
                        if not sides:
                            continue
                        for side in sides:
                            key = self.video_key(side)
                            video_path = info["video_path"].format(
                                video_key=key,
                                chunk_index=row[f"videos/{key}/chunk_index"],
                                file_index=row[f"videos/{key}/file_index"],
                            )
                            data_path = info["data_path"].format(
                                chunk_index=row["data/chunk_index"],
                                file_index=row["data/file_index"],
                            )
                            self.clips.append(
                                Clip(
                                    spec["name"],
                                    spec["group"],
                                    store_index,
                                    episode,
                                    side,
                                    row,
                                    data_path,
                                    video_path,
                                    fps,
                                    stride,
                                    key,
                                )
                            )
                        accepted += 1
                        if (
                            max_episodes_per_source
                            and accepted >= max_episodes_per_source
                        ):
                            break
                    if max_episodes_per_source and accepted >= max_episodes_per_source:
                        break
                if max_episodes_per_source and accepted >= max_episodes_per_source:
                    break
        self.paired_clips = defaultdict(dict)
        for clip in self.clips:
            self.paired_clips[self.key(clip)][clip.side] = clip
        self.clips = [
            arms.get("left", next(iter(arms.values())))
            for arms in self.paired_clips.values()
        ]

    @staticmethod
    def key(clip):
        return clip.source, clip.store_index, clip.data_path, clip.episode

    def roots(self, spec):
        return [spec["root"]]

    @abstractmethod
    def sides(self, info):
        pass

    @abstractmethod
    def video_key(self, side):
        pass

    def prepare_frames(self, clip, frames, native_size):
        return frames

    def _rows(self, clip, indices):
        key = (clip.store_index, clip.data_path)
        if key not in self._table_cache:
            columns = [
                "index",
                "episode_index",
                "frame_index",
                "timestamp",
            ]
            self._table_cache[key] = pq.read_table(
                io.BytesIO(self.stores[clip.store_index].read(clip.data_path)),
                columns=columns,
            )
            if len(self._table_cache) > 4:
                self._table_cache.popitem(last=False)
        self._table_cache.move_to_end(key)
        table = self._table_cache[key]
        local = np.asarray(indices) - int(table["index"][0].as_py())
        rows = table.take(local).to_pylist()
        if any(int(row["index"]) != int(index) for row, index in zip(rows, indices)):
            raise ValueError(
                "Stale episode metadata or discontinuous global frame indices"
            )
        return rows

    def _decode(self, clip, start, rng=None):
        absolute = (
            clip.row["dataset_from_index"]
            + start
            + np.arange(self.frames_per_sample) * clip.stride
        )
        rows = self._rows(clip, absolute)
        # A source discontinuity is a filtered sample, not a different target.
        if any(
            r["episode_index"] != clip.episode
            or r["frame_index"] != start + i * clip.stride
            for i, r in enumerate(rows)
        ):
            raise ValueError("Window crosses an episode or frame discontinuity")
        timestamps = np.asarray([r["timestamp"] for r in rows])
        if not np.allclose(
            np.diff(timestamps), clip.stride / clip.fps, atol=1 / clip.fps + 0.002
        ):
            raise ValueError("Discontinuous source timestamps")
        offset = clip.row[f"videos/{clip.video_key}/from_timestamp"]
        frames, native_size = video_frames(
            self.stores[clip.store_index].video_url(clip.video_path),
            timestamps + offset,
            clip.fps,
        )
        frames = self.prepare_frames(clip, frames, native_size)
        return pack_sample(
            frames, clip.source, f"{clip.source}:{clip.episode}:{clip.side}:{start}"
        )

    def head_frames(self, clip, start, stride):
        store = self.stores[clip.store_index]
        info = self.infos[clip.store_index]
        keys = tuple(k for k in self.head_keys if k in info["features"])
        candidates = global_video_candidates(info, clip.row, keys)
        if not candidates:
            return None
        _, path, offset = candidates[0]
        rows = self._rows(
            clip,
            clip.row["dataset_from_index"]
            + start
            + np.arange(self.frames_per_sample) * stride,
        )
        return video_frames(
            store.video_url(path),
            np.asarray([r["timestamp"] for r in rows]) + offset,
            clip.fps,
        )[0]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        for store in self.stores:
            store._client = None
        worker = get_worker_info()
        wid, count = (worker.id, worker.num_workers) if worker else (0, 1)
        shard, shards = self.rank * count + wid, self.world_size * count
        rng = random.Random(self.seed + self.epoch * 1000003 + shard)
        by_source = defaultdict(list)
        for clip in self.clips[shard::shards]:
            by_source[clip.source].append(clip)

        def stream(pool):
            while True:
                yielded = 0
                files = defaultdict(list)
                for clip in pool:
                    files[(clip.store_index, clip.data_path, clip.video_path)].append(
                        clip
                    )
                groups = list(files.values())
                rng.shuffle(groups)
                for group in groups:
                    rng.shuffle(group)
                    for clip in group:
                        windows = self.temporal_sampling.windows(
                            clip.row["length"], self.frames_per_sample, clip.fps, rng
                        )
                        rng.shuffle(windows)
                        for start, stride in windows:
                            try:
                                wrists = {
                                    side: self._decode(
                                        replace(other, stride=stride), start, rng
                                    )
                                    for side, other in self.paired_clips[
                                        self.key(clip)
                                    ].items()
                                }
                                yielded += 1
                                yield (
                                    wrists,
                                    (
                                        self.head_frames(clip, start, stride)
                                        if self.include_reference
                                        else None
                                    ),
                                )
                            except (OSError, ValueError) as error:
                                LOG.warning(
                                    "Filtered source=%s episode=%s start=%s error=%s",
                                    clip.source,
                                    clip.episode,
                                    start,
                                    type(error).__name__,
                                )
                if not yielded:
                    raise RuntimeError("No readable windows in this source shard")
                if not self.repeat:
                    return

        streams = {name: iter(stream(pool)) for name, pool in by_source.items()}
        while streams:
            names = list(streams)
            rng.shuffle(names)
            for name in names:
                try:
                    yield next(streams[name])
                    break
                except StopIteration:
                    del streams[name]
