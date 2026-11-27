"""Wire layouts for the supported robots."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Embodiment:
    wrists: tuple[str, ...]
    base_dim: int = 0

    @property
    def action_dim(self):
        return 8 * len(self.wrists) + self.base_dim

    def format_actions(self, actions):
        # Camera policies leave the mobile base stationary.
        return np.concatenate(
            (actions, np.zeros((len(actions), self.base_dim), dtype=actions.dtype)),
            axis=1,
        )


EMBODIMENTS = {
    "franka": Embodiment(("wrist",)),
    "piper": Embodiment(("wrist", "wrist_2")),
    "galaxea": Embodiment(("wrist", "wrist_2"), base_dim=3),
}
