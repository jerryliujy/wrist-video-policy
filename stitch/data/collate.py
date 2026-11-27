"""Batch camera-major RGB windows for latent encoding and expert supervision."""

import torch


class WindowCollator:
    def __init__(self, latent_stride=4):
        self.latent_stride = latent_stride

    def __call__(self, samples):
        c = samples[0]["num_cameras"]
        t = samples[0]["image"].shape[0] // c
        batch = {
            key: torch.stack([s[key] for s in samples])
            for key in ("image", "camera_slots", "expert_window", "video_window")
        }
        b = len(samples)
        history = batch["image"].reshape(b, c, t, *batch["image"].shape[2:])
        anchors = list(range(0, t, self.latent_stride))
        batch["teacher_window"] = history
        batch["image"] = history[:, :, anchors].flatten(1, 2)
        batch.update(
            num_cameras=c,
            anchor_indices=anchors,
            teacher_frames=t,
            latent_slots=len(anchors),
            source_names=[s["source"] for s in samples],
        )
        if "validation_id" in samples[0]:
            batch["validation_ids"] = [s["validation_id"] for s in samples]
        return batch


def wrist_images(batch, input_key="teacher_window"):
    history = batch[input_key]
    slots = batch["camera_slots"].to(history.device)
    indices = ((slots == 1) | (slots == 2)).nonzero(as_tuple=False)
    return history[indices[:, 0], indices[:, 1]], indices
