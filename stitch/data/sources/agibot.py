"""AgiBot RGB videos discovered from LeRobot episode metadata."""

from ..storage import Store
from .lerobot import LeRobotSource


class AgiBotSource(LeRobotSource):
    head_keys = ("global_image",)

    def roots(self, spec):
        store = Store(
            spec["root"],
            endpoint_url=spec.get("endpoint_url"),
            profile=spec.get("profile"),
        )
        if store.exists("meta/info.json"):
            return [store.root]
        return [
            store.root + folder
            for folder in store.subdirs()
            if store.exists(folder + "meta/info.json")
        ]

    def sides(self, info):
        return [
            side
            for side in ("left", "right")
            if self.video_key(side) in info["features"]
        ]

    def video_key(self, side):
        return {"left": "left_image", "right": "right_image"}[side]
