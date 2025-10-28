import torch
from torch import nn
from helpinn.torch.equations.differentiation import derivative
from helpinn.torch.equations.equation_class import Equation
from helpinn.physics.solvers import LieGeneratorsSolver1D
from helpinn.utils.dtypes import *

class Riccati(Equation):
    """Riccati equation data bag. When called, returns
        residual norm of the equation on reflection coefficient e(x)=A/B.
        e' = k'/(2k) * (1-e^2) + 2ike
        Args:
            name (str):
                Is needed to store losses or to get from Dataset
            norm (callable):
                The residual of an equation will be measured
                by this norm. Should contatin only the operations
                handled by the torch computational graph.
                E.g. Lp norm written in a propper way
            weight (float):
                Norm of residual will be multiplied
                by this weight. Is needed for 
                adaptive weighting
            x (torch.tensor):
                Domain over which to evaluate the function.
                Should require grad. Shape = (n_samples, n_dim)
            k (torch.tensor):
                Wavenumbers at x.
                Shape = (n_samples, 1)
            dk (torch.tensor):
                Derivative of k, so k'(x).
                Shape = (n_samples, 1)
        """
    def __init__(self, name, norm, weight, x, k, dk):
        super().__init__(name, norm, weight)
        self.x = x
        self.k = k
        self.dk = dk
        pass
    def get_pointwise_residual(self, model):
        """Returns the deviation of the equation at
        each given point. Values can be negative.

        Args:
            model (nn.Module): differentiable model function

        Returns:
            torch.tensor: Residuals of shape (n_samples, 1)
        """
        x = self.x
        k = self.k
        dk = self.dk

        u = model(x)
        du = derivative(u, x, 0)

        residual = du
        residual -= dk / (2 * k) * (1 - u**2) + 2 * 1j * k * u
        return residual
    
class HelmholtzFromRicattiData(Equation):
    def __init__(self, name, norm, weight, problem, u_true):
        super().__init__(name, norm, weight)
        self.lie_analytical_solver = LieGeneratorsSolver1D(problem)
        self.u_true = torch.tensor(u_true).view(-1, 1)
        pass
    def get_pointwise_residual(self, model):
        e_pred = model(self.lie_analytical_solver.x)
        u_pred = self.lie_analytical_solver.get_field_custom_e(e_pred)
        residual = self.u_true - u_pred
        return residual