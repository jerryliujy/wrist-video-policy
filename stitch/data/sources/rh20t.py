"""RH20T wrist RGB selected using the video sensor clock."""

import io

import av
import numpy as np
from botocore.exceptions import ClientError

from ..storage import video_frames
from ..transforms.images import pack_sample
from ..sampling import nearest_indices
from .base import EpisodeSource, UnusableRH20TEpisode


class RH20TSource(EpisodeSource):
    def __init__(self, spec, **common):
        super().__init__(spec, **common)
        self.wrist_cameras = {
            int(number): str(serial) for number, serial in spec["wrist_cameras"].items()
        }
        for number in self.wrist_cameras:
            folder = f"RH20T_cfg{number}/"
            for path in self.store.subdirs(folder):
                name = path.rstrip("/").split("/")[-1]
                if not name.startswith("task_") or "_human" in name:
                    continue
                identity = self.store.root + path
                self.records.append(
                    dict(identity=identity, path=path, config=int(number))
                )
                if self.max_episodes and len(self.records) >= self.max_episodes:
                    break
            if self.max_episodes and len(self.records) >= self.max_episodes:
                break
        if not self.records:
            raise ValueError(f"No RH20T episodes in {self.split}")

    def npy_dict(self, path):
        # RH20T's official format is a NumPy object dictionary.
        return np.load(io.BytesIO(self.store.read(path)), allow_pickle=True).item()

    def required_npy(self, relative):
        try:
            return self.npy_dict(relative)
        except FileNotFoundError:
            raise UnusableRH20TEpisode(f"missing {relative}") from None
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in {
                "NoSuchKey",
                "404",
                "NotFound",
            }:
                raise UnusableRH20TEpisode(f"missing {relative}") from None
            raise

    def decode_record(self, record, rng):
        path = record["path"]
        serial = self.wrist_cameras[record["config"]]
        timestamp_path = path + f"cam_{serial}/timestamps.npy"
        timestamps = np.asarray(
            self.required_npy(timestamp_path)["color"], dtype=np.int64
        )
        if len(timestamps) < self.frames:
            raise UnusableRH20TEpisode(
                f"in-hand cam_{serial} has {len(timestamps)} timestamps; need {self.frames}"
            )
        if np.any(np.diff(timestamps) <= 0):
            raise UnusableRH20TEpisode(
                f"in-hand cam_{serial} timestamps are not increasing"
            )
        video = path + f"cam_{serial}/color.mp4"
        if not self.store.exists(video):
            raise UnusableRH20TEpisode(f"missing {video}")
        with av.open(self.store.video_url(video), timeout=(15, 45)) as container:
            stream = container.streams.video[0]
            rate = float(stream.average_rate)
            if rate <= 0 or (stream.frames and stream.frames != len(timestamps)):
                raise UnusableRH20TEpisode(
                    f"in-hand cam_{serial} video frames={stream.frames}, timestamps={len(timestamps)}"
                )
            pts_start = float((stream.start_time or 0) * stream.time_base)
        if self.temporal_sampling:
            windows = self.temporal_sampling.timestamp_windows(
                timestamps, self.frames, rng
            )
        else:
            step = 1000.0 / self.fps
            windows = [
                (start, step)
                for start in np.arange(
                    float(timestamps[0]),
                    float(timestamps[-1]) - (self.frames - 1) * step + 1,
                    self.frames * step,
                )
            ]
        if self.split == "train":
            rng.shuffle(windows)
        for start, step in windows:
            targets = start + np.arange(self.frames) * step
            indices = nearest_indices(timestamps, targets)
            error = np.abs(timestamps[indices] - targets)
            if error.max() > float(
                self.spec.get("max_timestamp_error_ms", 100)
            ) or np.any(np.diff(indices) <= 0):
                continue
            # Encoded MP4 PTS is not wall-clock time. Map selected sensor
            # timestamps to frame ordinals before decoding.
            frames, _ = video_frames(
                self.store.video_url(video), pts_start + indices / rate, rate
            )
            yield pack_sample(
                frames, self.name, f"{record['identity']}:{serial}:{int(start)}"
            )


class RH20TWindowSource(RH20TSource):
    def decode_record(self, record, rng, **kwargs):
        for item in super().decode_record(record, rng):
            yield {"left": item}, None
