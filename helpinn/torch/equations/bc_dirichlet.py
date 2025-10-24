import torch
from helpinn.torch.equations.equation_class import Equation
from helpinn.utils.dtypes import *

class ZeroBC(Equation):
    def __init__(self, name, norm, weight, x0=0., device='cpu'):
        super().__init__(name, norm, weight)
        self.x0 = torch.tensor(x0, requires_grad=True, device=device).view(-1, 1)
        pass
    def get_pointwise_residual(self, model):
        x0 = self.x0
        u0 = model(x0)
        residual = u0
        return residual


class DirichletA(Equation):
    """Enforce the forward-going wave amplitude A to equal target at x=x0."""

    def __init__(
        self,
        name,
        norm,
        weight,
        x0: float,
        target: complex | float = 1.0,
        device: str = "cpu",
    ):
        super().__init__(name, norm, weight)
        self.x0 = torch.tensor(x0, requires_grad=True, device=device).view(-1, 1)
        self.target = torch.tensor(target, device=device, dtype=torch_complex).view(-1, 1)

    def get_pointwise_residual(self, model):
        A, _ = self._evaluate(model)
        return A - self.target

    def _evaluate(self, model):
        output = model(self.x0)
        A = output[..., 0:1]
        B = output[..., 1:2]
        return A, B


class DirichletB(Equation):
    """Enforce the backward-going wave amplitude B to vanish at x = x1."""

    def __init__(
        self,
        name,
        norm,
        weight,
        x1: float,
        target: complex | float = 0.0,
        device: str = "cpu",
    ):
        super().__init__(name, norm, weight)
        self.x1 = torch.tensor(x1, requires_grad=True, device=device).view(-1, 1)
        self.target = torch.tensor(target, device=device, dtype=torch_complex).view(-1, 1)

    def get_pointwise_residual(self, model):
        _, B = self._evaluate(model)
        return B - self.target

    def _evaluate(self, model):
        output = model(self.x1)
        A = output[..., 0:1]
        B = output[..., 1:2]
        return A, B
