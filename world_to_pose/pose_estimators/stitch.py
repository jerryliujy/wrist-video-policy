"""Bridge the shared generated-video contract to the independent Stitch package."""

import numpy as np

from ..sample_schema import SamplePoseOutput


class StitchAdapter:
    def __init__(self, config, *, predictor=None):
        from stitch.inference import StitchPredictor

        self.config = config
        self.predictor = (
            predictor
            if predictor is not None
            else StitchPredictor.from_checkpoint(
                config["checkpoint_path"],
                config["training_config_path"],
                device=config["device"],
            )
        )

    def frame_stride(self, temporal):
        return temporal.latent_stride

    def estimate(self, video):
        order = tuple(self.config["camera_order"])
        poses, openings = self.predictor.predict_latents(
            video.latents,
            camera_order=video.camera_order,
            selected_cameras=order,
            layout=video.latent_layout,
        )
        wrists = tuple(name for name in order if name in {"wrist", "wrist_2"})
        indices = [i * self.frame_stride(video.temporal) for i in range(poses.shape[2])]
        camera_indices = [order.index(name) for name in wrists]
        arm_indices = [{"wrist": 0, "wrist_2": 1}[name] for name in wrists]
        return SamplePoseOutput(
            np.asarray(poses[0, camera_indices]).transpose(1, 0, 2, 3),
            indices,
            np.asarray(openings[0])[:, arm_indices],
            wrists,
        )
