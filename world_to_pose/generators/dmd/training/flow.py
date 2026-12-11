"""Each adapter owns its model's assets, conditioning, noise grid and prediction convention."""

from abc import ABC, abstractmethod
from importlib import import_module


from ..sampling import sample_rectified_flow


def build_adapter(config):
    module, name = config["adapter"].split(":")
    return getattr(import_module(module), name)(config["model"])


def expand(values, x):
    return values.reshape(-1, *([1] * (x.ndim - 1)))


class FlowAdapter(ABC):
    def __init__(self, config):
        self.config = config

    @abstractmethod
    def load_model(self, trainable):
        """Build an independent copy of the original teacher on CPU."""

    @abstractmethod
    def block_types(self):
        """Transformer block types for FSDP auto-wrapping."""

    @abstractmethod
    def make_encoder(self, device):
        """Return a callable (RGB view mapping, instruction) -> condition tensor tree."""

    @abstractmethod
    def noise(self, condition):
        """Draw initial or intermediate Gaussian noise with the native latent shape."""

    @abstractmethod
    def sigmas(self, steps, device):
        """Return the native student grid in RF coordinates, including a final zero."""

    @abstractmethod
    def clean(self, model, x, sigma, condition, *, guided=False):
        """Estimate x0. Only the frozen teacher uses guided=True."""

    @abstractmethod
    def export(self, state, step):
        """Return the weight filename and the native inference payload."""

    def rollout(self, model, condition, steps, *, last_step_grad_only=False):
        def noise():
            return self.noise(condition)

        sigmas = self.sigmas(steps, condition["image"].device)

        def predict(x, sigma):
            return self.clean(model, x, sigma.expand(x.shape[0]), condition)

        return sample_rectified_flow(
            sigmas, noise, predict, last_step_grad_only=last_step_grad_only
        )
