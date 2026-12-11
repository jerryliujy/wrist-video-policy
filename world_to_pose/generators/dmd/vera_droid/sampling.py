"""VERA's native RF grid, per-slot time labels and image-conditioned forward."""

import torch

from ..sampling import sample_rectified_flow


def sigma_grid(steps, shift, device):
    times = torch.linspace(1, 0, steps + 1, device=device)
    return times * shift / (1 + (shift - 1) * times)


def velocity(model, history, future, time, prompt, clip, patch_size):
    batch, channels, slots, height, width = history.shape
    total_slots = slots + future.shape[2]
    _, patch_h, patch_w = patch_size
    image = history.new_zeros(batch, channels + 4, total_slots, height, width)
    video = torch.cat((history, future.to(history.dtype)), dim=2)
    output = model(
        video,
        t=time,
        context=prompt,
        clip_fea=clip,
        y=image,
        seq_len=total_slots * (height * width // (patch_h * patch_w)),
    )
    return output[:, :, slots:]


@torch.no_grad()
def sample_future(algorithm, context, prompt, clip, *, generator=None):
    batch, channels, history, height, width = context.shape

    def noise():
        return torch.randn(
            (batch, channels, algorithm.M, height, width),
            device=context.device,
            dtype=context.dtype,
            generator=generator,
        ).float()

    def predict_clean(future, sigma):
        time = (
            sigma.expand(batch, history + algorithm.M).clone()
            * algorithm.num_train_timesteps
        )
        time[:, :history] = 0
        v = velocity(
            algorithm.model, context, future, time, prompt, clip, algorithm.patch_size
        )
        return future - sigma * v.float()

    sigmas = sigma_grid(algorithm.sample_steps, algorithm.sample_shift, context.device)
    return sample_rectified_flow(sigmas, noise, predict_clean).to(context.dtype)
