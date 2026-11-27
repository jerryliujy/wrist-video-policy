from typing import Protocol
from .sample_schema import (
    PipelineSample,
    FutureImageGenerationResult,
    SamplePoseOutput,
    TemporalMetadata,
)


class VideoGenerator(Protocol):
    camera_order: tuple[str, ...]
    temporal: TemporalMetadata

    def generate(self, sample: PipelineSample) -> FutureImageGenerationResult: ...


class PoseEstimator(Protocol):
    def frame_stride(self, temporal: TemporalMetadata) -> int: ...

    def estimate(self, video: FutureImageGenerationResult) -> SamplePoseOutput: ...
