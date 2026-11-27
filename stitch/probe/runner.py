"""Probe multi-source latent/RGB pairs without duplicating their data pipeline."""

import json
from pathlib import Path

import torch

from ..models.connections.convolution import StitchConv2d
from ..training.runtime import move_batch
from .features import extract_block_features
from .ridge import RidgeStats


class LayerProbe:
    def __init__(self, cfg, encoder, backbone, device):
        self.cfg, self.encoder, self.backbone, self.device = (
            cfg,
            encoder,
            backbone,
            device,
        )

    @torch.no_grad()
    def run(
        self, loader, output, *, batches=20, max_blocks=24, max_rows=300000, ridge=1e-4
    ):
        output = Path(output)
        output.mkdir(parents=True)
        model_cfg = self.cfg["model"]["readout"]
        connection = StitchConv2d(
            model_cfg["latent_channels"], model_cfg["convolution"]
        )
        size_hw = tuple(model_cfg["image_size"])
        stats = {}
        generator = torch.Generator().manual_seed(self.cfg["train"]["seed"])
        iterator = iter(loader)
        for index in range(batches):
            batch = move_batch(next(iterator), self.device)
            latent = self.encoder(batch)
            images = self.encoder.layout.probe_images(batch, size_hw)
            b, cameras = batch["camera_slots"].shape
            times = batch["latent_slots"]
            valid = (batch["camera_slots"] == 1) | (batch["camera_slots"] == 2)
            latent = latent.reshape(b, cameras, times, *latent.shape[2:])[
                valid
            ].flatten(0, 1)
            images = images.reshape(b, cameras, times, *images.shape[2:])[valid]

            def consume(block, features):
                if block not in stats:
                    stats[block] = RidgeStats(connection.conv)
                stats[block].update(latent, features, max_rows // batches, generator)

            extract_block_features(self.backbone, images, size_hw, max_blocks, consume)
            print(
                f"probe batch={index + 1}/{batches} wrist_anchors={latent.shape[0]}",
                flush=True,
            )
        results = []
        for block, statistics in stats.items():
            layer = f"enc_blocks_{block}"
            fitted, mse = statistics.solve(
                model_cfg["latent_channels"], connection.cfg, ridge
            )
            filename = f"state_dict_{layer}.pt"
            torch.save(fitted.state_dict(), output / filename)
            results.append(
                {"key": layer, "mse": mse, "rows": statistics.rows, "path": filename}
            )
        results.sort(key=lambda row: row["mse"])
        best = results[0]
        torch.save(
            torch.load(output / best["path"], weights_only=True),
            output / "best_stitch.pt",
        )
        (output / "best_stitch_layer.txt").write_text(best["key"] + "\n")
        (output / "stitch_search.json").write_text(
            json.dumps(
                {
                    "best": best,
                    "ranked": results,
                    "resolved_config": self.cfg,
                    "metric": "ridge fitting feature MSE (not held-out pose accuracy)",
                    "batches": batches,
                    "ridge": ridge,
                    "max_rows": max_rows,
                },
                indent=2,
            )
        )
        return results
