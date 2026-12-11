"""One student update followed by critic updates on the same observation."""

from contextlib import nullcontext

import torch
from torch import distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import FullStateDictConfig, MixedPrecision, StateDictType
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.utils.data import DataLoader, DistributedSampler

from .data import move
from .objective import DistributionMatching


def build_models(adapter, device, distributed):
    def build(trainable):
        m = adapter.load_model(trainable)
        m.requires_grad_(trainable).train(trainable)
        if distributed:
            return FSDP(
                m,
                device_id=device,
                use_orig_params=True,
                auto_wrap_policy=ModuleWrapPolicy(adapter.block_types()),
                mixed_precision=MixedPrecision(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.float32,
                    cast_root_forward_inputs=False,
                ),
            )
        return m.to(device)

    return build(False), build(True), build(True)


class StudentEMA:
    """Keep this rank's EMA parameter shards on CPU and gather only at export."""

    def __init__(self, student, decay):
        self.decay = decay
        self.averages = [p.detach().to("cpu", copy=True) for p in student.parameters()]

    @torch.no_grad()
    def update(self, student):
        for avg, p in zip(self.averages, student.parameters(), strict=True):
            avg.lerp_(p.detach().cpu(), 1 - self.decay)

    @torch.no_grad()
    def save(self, adapter, student, step, output, rank, keep):
        params = list(student.parameters())
        original = [p.detach().to("cpu", copy=True) for p in params]
        try:
            for p, avg in zip(params, self.averages, strict=True):
                p.copy_(avg)
            context = (
                FSDP.state_dict_type(
                    student,
                    StateDictType.FULL_STATE_DICT,
                    FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
                )
                if isinstance(student, FSDP)
                else nullcontext()
            )
            with context:
                state = student.state_dict()
                if rank == 0:
                    weights = {
                        k: v.detach().to("cpu", torch.bfloat16, copy=True)
                        if v.is_floating_point()
                        else v.detach().cpu().clone()
                        for k, v in state.items()
                    }
        finally:
            for p, saved in zip(params, original, strict=True):
                p.copy_(saved)
        if rank == 0:
            name, payload = adapter.export(weights, step)
            directory = output / f"step_{step:06d}"
            directory.mkdir()
            temporary = directory / (name + ".partial")
            torch.save(payload, temporary)
            temporary.replace(directory / name)
            for old in sorted(output.glob(f"step_*/{name}"))[:-keep]:
                old.unlink()
                if not any(old.parent.iterdir()):
                    old.parent.rmdir()
            print(f"Saved EMA {directory / name}", flush=True)


def optimize(loss, model, optimizer):
    loss.backward()
    norm = (
        model.clip_grad_norm_(1.0)
        if isinstance(model, FSDP)
        else torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    )
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite DMD gradient")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def train(adapter, dataset, cfg, output, device, rank=0, world_size=1):
    distributed = world_size > 1
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    if distributed:
        dist.barrier()
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, seed=cfg["seed"]
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        sampler=sampler,
        num_workers=cfg["workers"],
        persistent_workers=cfg["workers"] > 0,
    )
    torch.manual_seed(cfg["seed"])
    teacher, student, critic = build_models(adapter, device, distributed)
    ema = StudentEMA(student, cfg["ema_decay"])
    objective = DistributionMatching(adapter, cfg["rollout_steps"], cfg["noise_shift"])
    opt = torch.optim.AdamW(
        student.parameters(),
        lr=cfg["lr"],
        betas=(0.9, 0.95),
        weight_decay=0.01,
        foreach=False,
    )
    fake_opt = torch.optim.AdamW(
        critic.parameters(),
        lr=cfg["critic_lr"],
        betas=(0.0, 0.999),
        weight_decay=0.01,
        foreach=False,
    )
    torch.manual_seed(cfg["seed"] + rank)
    step = epoch = 0
    while step < cfg["steps"]:
        sampler.set_epoch(epoch)
        for batch in loader:
            condition = move(batch, device)
            step += 1
            for group in opt.param_groups:
                group["lr"] = cfg["lr"] * min(1.0, step / max(1, cfg["warmup_steps"]))
            critic.eval()
            # The early student passes are no-grad. Do not reuse their cast weights
            # on the final differentiable pass or during checkpoint recomputation.
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                cache_enabled=False,
                enabled=device.type == "cuda",
            ):
                loss = objective.student_loss(student, teacher, critic, condition)
            optimize(loss, student, opt)
            ema.update(student)
            critic.train()
            fake_losses = []
            for _ in range(cfg["critic_updates"]):
                with torch.autocast(
                    device.type,
                    dtype=torch.bfloat16,
                    cache_enabled=False,
                    enabled=device.type == "cuda",
                ):
                    fake_loss = objective.critic_loss(student, critic, condition)
                optimize(fake_loss, critic, fake_opt)
                fake_losses.append(fake_loss.detach())
            values = torch.stack([loss.detach(), torch.stack(fake_losses).mean()])
            if distributed:
                dist.all_reduce(values)
                values /= world_size
            if rank == 0:
                print(
                    f"step={step} student={values[0].item():.6g} critic={values[1].item():.6g}",
                    flush=True,
                )
            if step % cfg["save_every"] == 0 or step == cfg["steps"]:
                ema.save(adapter, student, step, output, rank, cfg["keep"])
            if step == cfg["steps"]:
                break
        epoch += 1
