"""DMD-only RF objective. See the rCM reference in docs/dmd/README.md."""

import torch

from .flow import expand


class DistributionMatching:
    def __init__(self, adapter, steps, noise_shift):
        self.flow = adapter
        self.steps = steps
        self.noise_shift = noise_shift

    def perturb(self, clean):
        u = torch.rand(clean.shape[0], device=clean.device, dtype=torch.float64)
        sigma = (self.noise_shift * u / (1 + (self.noise_shift - 1) * u)).clamp_min(
            1e-8
        )
        s = expand(sigma, clean)
        noise = torch.randn_like(clean, dtype=torch.float32)
        x = (1 - s) * clean.detach() + s * noise
        beta = sigma / torch.hypot(1 - sigma, sigma)
        return x.float(), sigma.float(), expand(beta, clean)

    def student_loss(self, student, teacher, critic, condition):
        clean = self.flow.rollout(
            student, condition, self.steps, last_step_grad_only=True
        )
        with torch.no_grad():
            noisy, sigma, _ = self.perturb(clean)
            real = self.flow.clean(teacher, noisy, sigma, condition, guided=True)
            fake = self.flow.clean(critic, noisy, sigma, condition)
            dims = tuple(range(1, clean.ndim))
            weight = (
                (clean.double() - real.double())
                .abs()
                .mean(dims, keepdim=True)
                .clamp_min(1e-5)
            )
            direction = (fake.double() - real.double()) / weight
            target = clean.double() - direction
        return (clean.double() - target).square().mean()

    def critic_loss(self, student, critic, condition):
        with torch.no_grad():
            clean = self.flow.rollout(student, condition, self.steps)
            noisy, sigma, beta = self.perturb(clean)
        prediction = self.flow.clean(critic, noisy, sigma, condition)
        return ((prediction.double() - clean.double()) / beta).square().mean()
