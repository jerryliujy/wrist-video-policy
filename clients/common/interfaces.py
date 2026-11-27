"""Replace Robot or Cameras to connect a different device interface."""

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
import time
from urllib.request import urlopen

import numpy as np


@dataclass
class ArmState:
    joints: np.ndarray
    opening: float
    base_from_tool: np.ndarray


class Robot(ABC):
    @abstractmethod
    def connect(self): ...

    @abstractmethod
    def read(self) -> dict[str, ArmState]: ...

    @abstractmethod
    def send(self, references: dict[str, np.ndarray]): ...

    @abstractmethod
    def stop(self): ...

    @abstractmethod
    def close(self): ...


class Cameras(ABC):
    @abstractmethod
    def read(self) -> dict[str, np.ndarray]:
        """Return camera-name -> uint8 HWC RGB, at native resolution."""

    @abstractmethod
    def close(self): ...


class HttpCameras(Cameras):
    """Read NPZ camera feeds and check publication timestamps."""

    def __init__(self, sources, timeout_s, max_age_s, max_skew_s):
        self.sources = sources
        self.timeout = timeout_s
        self.max_age, self.max_skew = max_age_s, max_skew_s
        self.pool = ThreadPoolExecutor(max_workers=len(sources))

    def _read(self, source):
        with urlopen(source["url"], timeout=self.timeout) as response:
            with np.load(BytesIO(response.read()), allow_pickle=False) as data:
                image = data[source["image_key"]]
                stamp = float(data[source["timestamp_key"]])
        if source["color_order"] == "bgr":
            image = image[..., ::-1]
        return np.ascontiguousarray(image), stamp

    def read(self):
        futures = {
            name: self.pool.submit(self._read, source)
            for name, source in self.sources.items()
        }
        frames = {name: future.result() for name, future in futures.items()}
        stamps = np.array([stamp for _, stamp in frames.values()])
        if (
            np.max(time.time() - stamps) > self.max_age
            or np.ptp(stamps) > self.max_skew
        ):
            raise RuntimeError("Camera frames are stale or out of sync")
        return {name: image for name, (image, _) in frames.items()}

    def close(self):
        self.pool.shutdown(wait=True)
