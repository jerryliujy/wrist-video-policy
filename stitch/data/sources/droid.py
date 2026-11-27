"""DROID wrist RGB and exterior views."""

import cv2
from .lerobot import LeRobotSource


class DroidSource(LeRobotSource):
    head_keys = (
        "observation.images.left_external",
        "observation.images.right_external",
    )

    def sides(self, info):
        return ["wrist"]

    def video_key(self, side):
        return "observation.images.wrist"

    def prepare_frames(self, clip, frames, native_size):
        if self.specs[clip.source].get("wrist_image_rotation") == "rot180":
            return [cv2.rotate(frame, cv2.ROTATE_180) for frame in frames]
        return frames
