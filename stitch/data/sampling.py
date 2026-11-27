"""Random observation FPS and dense video windows."""

import numpy as np


class WristTemporalSampling:
    def __init__(self, config):
        self.observation_fps = tuple(float(x) for x in config["observation_fps"])
        self.anchor_stride = int(config.get("anchor_stride", 4))

    def strides(self, native_fps):
        # Preserve frequency-choice multiplicity after native-rate rounding.
        choices = sorted(set(min(float(native_fps), f) for f in self.observation_fps))
        return [self.anchor_stride * max(1, round(native_fps / f)) for f in choices]

    def windows(self, length, frames, native_fps, rng):
        strides = self.strides(native_fps)
        windows = []
        start = 0
        while True:
            available = [s for s in strides if start + (frames - 1) * s < length]
            if not available:
                break
            stride = rng.choice(available)
            windows.append((start, stride))
            start += frames * stride
        return windows

    def timestamp_windows(self, timestamps_ms, frames, rng):
        """Sparse anchors on an irregular sensor clock (not MP4 playback FPS).

        RH20T has gaps and no fixed native sensor FPS. Use the requested
        observation frequency directly; the loader checks nearest-frame error,
        distinct indices and episode boundaries before accepting a window.
        """
        first, last = float(timestamps_ms[0]), float(timestamps_ms[-1])
        steps = [
            1000.0 * self.anchor_stride / f for f in sorted(set(self.observation_fps))
        ]
        windows = []
        start = first
        while True:
            available = [step for step in steps if start + (frames - 1) * step <= last]
            if not available:
                break
            step = rng.choice(available)
            windows.append((start, step))
            start += frames * step
        return windows


class DenseWindowSampling:
    def __init__(self, config, frames):
        self.sparse = WristTemporalSampling(config)
        self.anchor_stride = self.sparse.anchor_stride
        self.frames = frames
        self.anchor_frames = 1 + (frames - 1) // self.anchor_stride

    @property
    def indexing_config(self):
        # Dataset constructors use this minimum dense stride to filter lengths.
        return dict(observation_fps=list(self.sparse.observation_fps), anchor_stride=1)

    def strides(self, native_fps):
        return [
            stride // self.anchor_stride for stride in self.sparse.strides(native_fps)
        ]

    def windows(self, length, frames, native_fps, rng):
        return [
            (start, stride // self.anchor_stride)
            for start, stride in self.sparse.windows(
                length, self.anchor_frames, native_fps, rng
            )
        ]

    def timestamp_windows(self, timestamps_ms, frames, rng):
        return [
            (start, step / self.anchor_stride)
            for start, step in self.sparse.timestamp_windows(
                timestamps_ms, self.anchor_frames, rng
            )
        ]


def nearest_indices(timestamps, targets):
    right = np.searchsorted(timestamps, targets).clip(0, len(timestamps) - 1)
    left = (right - 1).clip(0)
    return np.where(
        abs(timestamps[left] - targets) <= abs(timestamps[right] - targets), left, right
    )
