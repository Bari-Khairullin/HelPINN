import torch
from torch import nn
from helpinn.torch.equations.equation_class import Equation
from helpinn.utils.dtypes import *

class DataEqn(Equation):
    def __init__(
            self,
            name,
            norm,
            weight,
            x: torch.tensor,
            u_true: torch.tensor,
            abs: bool=False
    ):
        """Measures the pointwise deviation of
        predicted values and given u_true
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
                Shape = (n_samples, n_dim)
            u_true (torch.tensor):
                True values of u at each x.
                Shape = (n_samples, 1)
            abs (bool): 
                whether to consider the deviation of
                absolute value only (ignores phase difference)
        """
        super().__init__(name, norm, weight)
        assert x.dtype == torch_float
        assert x.size(0) == u_true.size(0)

        self.x = x
        self.u_true = u_true
        self.abs = abs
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
        u_true = self.u_true
        u = model(x)

        if self.abs:
            u = u.abs()
            u_true = u_true.abs()
        residual = u - u_true
        return residual
