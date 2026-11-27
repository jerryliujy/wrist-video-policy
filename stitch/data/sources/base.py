"""Shared episode iteration; each source owns indexing and decoding."""

import logging
import random
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict

from botocore.exceptions import ClientError
from torch.utils.data import IterableDataset, get_worker_info

from ..storage import Store

LOG = logging.getLogger(__name__)


class UnusableRH20TEpisode(Exception):
    """A permanently unusable episode, e.g. a missing wrist RGB stream."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class EpisodeSource(IterableDataset, ABC):

    def __init__(
        self,
        spec,
        *,
        split,
        target_fps,
        frames_per_sample,
        image_size,
        rank,
        world_size,
        repeat,
        seed,
        max_episodes_per_source=None,
        temporal_sampling=None,
    ):
        from ..sampling import WristTemporalSampling

        self.temporal_sampling = (
            WristTemporalSampling(temporal_sampling) if temporal_sampling else None
        )
        self.spec = spec
        self.name = spec["name"]
        self.split = split
        self.fps = int(target_fps)
        self.frames = int(frames_per_sample)
        self.size = tuple(map(int, image_size))
        self.rank, self.world_size = rank, world_size
        self.repeat, self.seed, self.epoch = repeat, seed, 0
        self.max_episodes = max_episodes_per_source
        self.store = Store(
            spec["root"],
            endpoint_url=spec.get("endpoint_url"),
            profile=spec.get("profile"),
        )
        self.records = []
        self.cache = OrderedDict()
        self.unusable_records = {}

    @abstractmethod
    def decode_record(self, record, rng, **kwargs):
        pass

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        # Native RH20T lengths are known only after reading timestamp objects.
        return max(1, len(self.records) // self.world_size)

    def __iter__(self):
        self.store._client = None
        self.cache = OrderedDict()
        worker = get_worker_info()
        wid, count = (worker.id, worker.num_workers) if worker else (0, 1)
        shard, shards = self.rank * count + wid, self.world_size * count
        records = self.records[shard::shards]
        if not records:
            raise RuntimeError(f"No {self.name} records for shard {shard}/{shards}")
        rng = random.Random(self.seed + self.epoch * 1000003 + shard)
        while True:
            # Keep episodes from one remote Parquet adjacent, as in the
            # original loader; randomizing individual episodes thrashes S3.
            groups = defaultdict(list)
            for record in records:
                if "episode" in record:
                    ep = record["episode"]
                    key = (
                        record["root"],
                        ep["data/chunk_index"],
                        ep["data/file_index"],
                    )
                else:
                    key = record["path"]
                groups[key].append(record)
            ordered = list(groups.values())
            if self.split == "train":
                rng.shuffle(ordered)
                for group in ordered:
                    rng.shuffle(group)
            yielded = failed = skipped = 0
            for record in (record for group in ordered for record in group):
                if record["identity"] in self.unusable_records:
                    continue
                try:
                    for sample in self.decode_record(record, rng):
                        yielded += 1
                        yield sample
                except UnusableRH20TEpisode as error:
                    skipped += 1
                    self.unusable_records[record["identity"]] = error.reason
                    if skipped <= 5 or skipped % 100 == 0:
                        LOG.warning(
                            "%s unavailable %s (%s), skipped=%d",
                            self.name,
                            record["identity"],
                            error.reason,
                            skipped,
                        )
                except (OSError, ValueError, ClientError) as error:
                    failed += 1
                    # Do not print decoder errors containing credential-bearing URLs.
                    if failed <= 5 or failed % 100 == 0:
                        LOG.warning(
                            "%s skipped %s (%s), failures=%d",
                            self.name,
                            record["identity"],
                            type(error).__name__,
                            failed,
                        )
            if skipped:
                LOG.info(
                    "%s shard=%d unavailable_episodes=%d transient_failures=%d",
                    self.name,
                    shard,
                    skipped,
                    failed,
                )
            if not yielded:
                raise RuntimeError(
                    f"No readable {self.name} samples on shard {shard}; "
                    f"unavailable={len(self.unusable_records)} failures={failed}"
                )
            if not self.repeat:
                return

    def cached(self, key, reader):
        if key not in self.cache:
            self.cache[key] = reader()
        self.cache.move_to_end(key)
        while len(self.cache) > 2:
            self.cache.popitem(last=False)
        return self.cache[key]
