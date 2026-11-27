"""Optimizer-step training with shared data, frozen targets and resumable state."""

import json
import logging
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel

from ..checkpoints.training import CheckpointStore
from .optimizer import set_learning_rate
from .runtime import move_batch
from .validation import Validator

LOG = logging.getLogger(__name__)


class Trainer:
    def __init__(self, cfg, model, encoder, objective, optimizer, data, runtime):
        self.cfg, self.runtime = cfg, runtime
        self.model, self.encoder, self.objective = model, encoder, objective
        self.optimizer, self.data = optimizer, data
        self.store = CheckpointStore(cfg["output_dir"])
        self.step = 0
        self.run = None
        self.amp = cfg["train"]["amp"] and runtime.device.type == "cuda"

    def setup_logging(self, resume):
        if not self.runtime.primary:
            return
        output = Path(self.cfg["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        import yaml

        (output / "training_config.yaml").write_text(
            yaml.safe_dump(self.cfg, sort_keys=False)
        )
        self.model_config = output / "architecture.yaml"
        from dataclasses import asdict

        self.model_config.write_text(yaml.safe_dump(asdict(self.model.config)))
        if self.cfg["wandb"]["enabled"]:
            import wandb

            identity = output / "wandb_run_id.txt"
            options = dict(self.cfg["wandb"])
            options.pop("enabled")
            if resume:
                options.update(id=identity.read_text().strip(), resume="must")
            self.run = wandb.init(**options, config=self.cfg, dir=str(output))
            identity.write_text(self.run.id)

    def validate(self, validator):
        metrics = validator.run(self.model, self.encoder, self.objective, self.amp)
        if self.runtime.primary:
            record = {"step": self.step, "sources": metrics}
            with (Path(self.cfg["output_dir"]) / "validation.jsonl").open(
                "a"
            ) as handle:
                handle.write(json.dumps(record) + "\n")
            LOG.info("validation step=%d %s", self.step, metrics)
            if self.run:
                self.run.log(
                    {
                        f"val/{source}/{name}": value
                        for source, values in metrics.items()
                        for name, value in values.items()
                        if isinstance(value, (int, float))
                    },
                    step=self.step,
                )

    def fit(self, resume=False, checkpoint=None):
        if resume:
            self.step = self.store.restore(self.model, self.optimizer, checkpoint)
            LOG.info("Resumed model and optimizer at step=%d", self.step)
        self.setup_logging(resume)
        self.runtime.barrier()
        train_loader = self.data.train_dataloader()
        validator = Validator(self.data.validation_dataloaders(), self.runtime)
        if self.cfg["train"]["validate_at_start"]:
            self.validate(validator)
        distributed = self.model
        if self.runtime.world_size > 1:
            distributed = DistributedDataParallel(
                self.model,
                device_ids=(
                    [self.runtime.device.index]
                    if self.runtime.device.type == "cuda"
                    else None
                ),
                find_unused_parameters=True,
            )
        iterator = iter(train_loader)
        epoch = 0
        settings = self.cfg["train"]
        while self.step < settings["steps"]:
            started = time.monotonic()
            self.model.train()
            lr = set_learning_rate(
                self.optimizer, self.step, settings["steps"], self.cfg["optim"]
            )
            self.optimizer.zero_grad(set_to_none=True)
            sums = torch.zeros(4, device=self.runtime.device)
            for micro in range(settings["accum_steps"]):
                try:
                    batch = next(iterator)
                except StopIteration:
                    epoch += 1
                    self.data.set_epoch(epoch)
                    iterator = iter(train_loader)
                    batch = next(iterator)
                batch = move_batch(batch, self.runtime.device)
                latent = self.encoder(batch)
                sync = (
                    distributed.no_sync()
                    if self.runtime.world_size > 1
                    and micro + 1 < settings["accum_steps"]
                    else nullcontext()
                )
                with sync:
                    with torch.autocast(
                        self.runtime.device.type, dtype=torch.bfloat16, enabled=self.amp
                    ):
                        prediction = distributed(
                            latent,
                            camera_slots=batch["camera_slots"],
                            num_times=batch["latent_slots"],
                            return_stages=True,
                            noise_sigma=self.cfg["model"]["flow_noise_sigma_max"],
                        )
                    loss, metrics = self.objective(prediction, batch)
                    (loss / settings["accum_steps"]).backward()
                sums += torch.stack(list(metrics.values())) / settings["accum_steps"]
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.cfg["optim"]["max_grad_norm"],
                error_if_nonfinite=True,
            )
            self.optimizer.step()
            self.step += 1
            values = self.runtime.sum(sums) / self.runtime.world_size
            if self.runtime.primary and self.step % settings["log_every"] == 0:
                metrics = dict(
                    zip(
                        ("loss", "translation_l1", "quaternion_l1", "gripper_loss"),
                        values.tolist(),
                    )
                )
                metrics.update(lr=lr, seconds_per_step=time.monotonic() - started)
                LOG.info("train step=%d/%d %s", self.step, settings["steps"], metrics)
                if self.run:
                    self.run.log(
                        {f"train/{key}": value for key, value in metrics.items()},
                        step=self.step,
                    )
            final = self.step == settings["steps"]
            # Save first: a subsequent validation decoder failure must be resumable.
            if final or self.step % settings["save_every"] == 0:
                if self.runtime.primary:
                    self.store.save(
                        self.model,
                        self.optimizer,
                        self.step,
                        self.run.id if self.run else None,
                    )
                self.runtime.barrier()
            if final or self.step % settings["validate_every"] == 0:
                self.validate(validator)
        if self.run:
            self.run.finish()
