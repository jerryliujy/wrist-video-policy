"""Rectified-flow endpoint prediction with fresh noise between student steps."""

from contextlib import nullcontext

import torch


def sample_rectified_flow(
    sigmas, draw_noise, predict_clean, *, last_step_grad_only=False
):
    future = draw_noise()
    for i, sigma in enumerate(sigmas[:-1]):
        final = i + 2 == len(sigmas)
        with torch.no_grad() if last_step_grad_only and not final else nullcontext():
            clean = predict_clean(future, sigma)
        if not final:
            following = sigmas[i + 1]
            future = (1 - following) * clean + following * draw_noise()
    return clean
