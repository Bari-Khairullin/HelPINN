"""Exponential residual weights along the spatial training direction."""

import numpy as np
import torch


def causal_weights(losses, epsilon):
    """Use only the losses of preceding blocks, with detached weights."""
    if epsilon == 0:
        return torch.ones_like(losses) if isinstance(losses, torch.Tensor) else np.ones_like(losses)
    if isinstance(losses, torch.Tensor):
        losses = losses.detach()
        cumulative = torch.cat((torch.zeros_like(losses[:1]), losses[:-1].cumsum(0)))
        return torch.exp(-epsilon * cumulative)
    return np.exp(-epsilon * np.r_[0.0, np.cumsum(losses[:-1])])


class SpatialResidualNorm:
    """Group points in order and average the weighted squared pointwise residual."""

    def __init__(self, points, *, scale, epsilon, blocks=8):
        self.groups = torch.tensor_split(points.argsort(), blocks)
        self.scale = scale
        self.epsilon = epsilon
        self.frozen = None
        self.min_weight = 1.0

    def weights(self, squares):
        losses = torch.stack([squares[group].mean() for group in self.groups]) * self.scale
        weights = causal_weights(losses, self.epsilon)
        self.min_weight = min(self.min_weight, weights[-1].item())
        return weights

    def freeze(self, residual):
        self.frozen = self.weights(residual.detach().abs().square().flatten())

    def __call__(self, residual):
        squares = residual.abs().square().flatten()
        weights = self.frozen if self.frozen is not None else self.weights(squares)
        totals = torch.stack([squares[group].sum() for group in self.groups])
        return (weights * totals).sum() / squares.numel()
