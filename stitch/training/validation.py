"""Evaluate every fixed manifest window, once across all ranks."""

import torch

from .runtime import move_batch


class Validator:
    def __init__(self, loaders, runtime):
        self.loaders, self.runtime = loaders, runtime

    @torch.no_grad()
    def run(self, model, encoder, objective, amp):
        model.eval()
        result = {}
        for source, loader in self.loaders.items():
            totals = torch.zeros(5, dtype=torch.float64, device=self.runtime.device)
            for batch in loader:
                batch = move_batch(batch, self.runtime.device)
                latent = encoder(batch)
                with torch.autocast(
                    self.runtime.device.type, dtype=torch.bfloat16, enabled=amp
                ):
                    output = model(
                        latent,
                        camera_slots=batch["camera_slots"],
                        num_times=batch["latent_slots"],
                        return_stages=True,
                    )
                _, metrics = objective(output, batch)
                size = batch["image"].shape[0]
                totals[:4] += torch.stack(list(metrics.values())).double() * size
                totals[4] += size
            totals = self.runtime.sum(totals)
            skipped = self.runtime.gather(getattr(loader, "skipped", []))
            if totals[4] == 0:
                raise RuntimeError(
                    f"No readable fixed validation windows for {source}: {skipped}"
                )
            result[source] = dict(
                zip(
                    ("loss", "translation_l1", "quaternion_l1", "gripper_loss"),
                    (totals[:4] / totals[4]).tolist(),
                )
            )
            result[source]["windows"] = int(totals[4])
            result[source]["skipped"] = skipped
            result[source]["requested_windows"] = int(totals[4]) + len(skipped)
            result[source]["coverage"] = float(totals[4]) / (
                int(totals[4]) + len(skipped)
            )
        model.train()
        return result
