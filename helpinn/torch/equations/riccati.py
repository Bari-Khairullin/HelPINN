"""Riccati residual and field reconstruction in a fixed wave basis."""

import torch

from .differentiation import derivative
from .equation_class import Equation


class Riccati(Equation):
    """Residual for the backward/forward amplitude ratio on y = z_right - z."""

    def __init__(self, name, norm, weight, y, contrast, carrier):
        super().__init__(name, norm, weight)
        self.y = y
        self.contrast = contrast
        self.carrier = carrier

    def get_pointwise_residual(self, model):
        ratio = model(self.y)
        return (
            derivative(ratio, self.y, 0)
            - 2j * self.carrier * ratio
            - 1j * self.contrast * (1 + ratio).square()
        )


def reconstruct_field(y, contrast, carrier, ratio):
    """Recover u=A+B from the learned B/A with A=1 at the incident plane."""
    log_derivative = -1j * (carrier + contrast * (1 + ratio))
    increments = (log_derivative[:-1] + log_derivative[1:]) * torch.diff(y) / 2
    log_amplitude = torch.cat((torch.zeros_like(ratio[:1]), torch.cumsum(increments, 0)))
    forward = torch.exp(log_amplitude - log_amplitude[-1])
    return ((1 + ratio) * forward).flip(0), ratio[-1], forward[0]
