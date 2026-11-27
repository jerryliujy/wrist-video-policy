"""Read original camera-pose checkpoints or the smaller exported readout."""

import torch


def readout_state(state):
    # The removed tensors belong exclusively to the training VAE and unused
    # relative-twist normalization. Every pose/gripper/readout tensor loads strictly.
    return {
        key: value
        for key, value in state.items()
        if not key.startswith("vae.") and key not in {"pose_q01", "pose_q99"}
    }


def load_weights(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(readout_state(state), strict=True)
