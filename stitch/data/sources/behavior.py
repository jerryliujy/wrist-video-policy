"""BEHAVIOR wrist and head RGB streams."""

from .lerobot import LeRobotSource


class BehaviorSource(LeRobotSource):
    head_keys = ("observation.rgb.zed_link_camera_0",)

    def sides(self, info):
        return [
            side
            for side in ("left", "right")
            if self.video_key(side) in info["features"]
        ]

    def video_key(self, side):
        return f"observation.rgb.{side}_realsense_link_camera_0"
