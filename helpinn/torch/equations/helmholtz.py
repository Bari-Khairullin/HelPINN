import torch
from torch import nn
from helpinn.torch.equations.differentiation import laplacian
from helpinn.torch.equations.equation_class import Equation
from helpinn.utils.dtypes import *

class HelmholtzEqn(Equation):
    def __init__(
            self,
            name,
            norm,
            weight,
            x: torch.tensor,
            k2: torch.tensor
    ):
        """Helmholtz equation data bag. When called, returns
        residual norm of the equation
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
            k2 (torch.tensor):
                Squared wavenumbers at x.
                Shape = (n_samples, 1)
        """
        super().__init__(name, norm, weight)
        assert x.dtype == torch_float
        assert x.requires_grad
        assert x.shape == k2.shape
        assert (k2.dtype == torch_complex) or (k2.dtype == torch_float)

        self.x = x
        self.k2 = k2
        pass
    
    def get_pointwise_residual(self, model: nn.Module):
        """Returns the deviation of the equation at
        each given point. Values can be negative.

        Args:
            model (nn.Module): differentiable model function

        Returns:
            torch.tensor: Residuals of shape (n_samples, 1)
        """
        x = self.x
        u = model(x)
        Lu = laplacian(u, x)
        k2 = self.k2

        residual = Lu + k2 * u
        return residual
    
    def __call__(self, model: nn.Module, weighted: bool=False):
        """Returns norm of residuals

        Args:
            model (nn.Module): differentiable model function
            weighted (bool): whether to consider the weight of eqn

        Returns:
            torch.tensor: result of shape (1,)
        """
        residual = self.get_pointwise_residual(model=model)
        if weighted:
            residual *= self.weight
        return residual
