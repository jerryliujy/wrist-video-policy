"""Load the installed VGGT backbone before removing its early DINO blocks."""

import torch


def load_vggt(checkpoint):
    from vggt.models.vggt import VGGT

    model = VGGT(enable_depth=False, enable_point=False, enable_track=False)
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    saved = saved.get("model", saved)
    # VGGT training checkpoints also carry dense/gripper heads, unused here.
    state = {key.removeprefix("module."): value for key, value in saved.items()}
    state = {
        key: value
        for key, value in state.items()
        if not key.startswith(
            ("depth_head.", "point_head.", "track_head.", "gripper_head.")
        )
    }
    model.load_state_dict(state, strict=True)
    return model
