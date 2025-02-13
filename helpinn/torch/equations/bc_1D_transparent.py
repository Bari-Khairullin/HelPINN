import torch
from torch import nn
from helpinn.torch.equations.equation_class import Equation
from helpinn.torch.equations.differentiation import derivative
from helpinn.utils.dtypes import *

class TBC_1D_Left(Equation):
    def __init__(
            self,
            name,
            norm,
            weight,
            x: torch.tensor,
            k_inc: float,
            A: float
    ):
        """Measures the pointwise deviation
        from the Transparent Boundary Condition
        of an incoming wave from the left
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
            k_inc (float):
                Incoming wavenumber
            A (float):
                Incoming wave amplitude
        """
        super().__init__(name, norm, weight)
        assert x.dtype == torch_float

        self.x = x
        self.k_inc = k_inc
        self.A = A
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
        k_inc = self.k_inc
        A = self.A

        u = model(x)
        Du = derivative(u, x, 0)
        

        residual = Du
        residual += 1j * k_inc * u
        residual -= 2j * k_inc * A * torch.exp(1j * k_inc * x)
        return residual
    
    def __call__(self, model: nn.Module, weighted: bool=False):
        """Return norm of residuals

        Args:
            model (nn.Module): differentiable model function
            weighted (bool): whether to multiply by the weight

        Returns:
            torch.tensor: result of shape (1,)
        """
        residual = self.get_pointwise_residual(model=model)
        if weighted:
            residual *= self.weight
        return residual


class TBC_1D_Right(Equation):
    def __init__(
            self,
            name,
            norm,
            weight,
            x: torch.tensor,
            k_out: float
    ):
        """Measures the pointwise deviation
        from the Transparent Boundary Condition
        of an outgoing wave to the right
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
            k_out (float):
                Outgoing wavenumber
        """
        super().__init__(name, norm, weight)
        assert x.dtype == torch_float

        self.x = x
        self.k_out = k_out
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
        k_out = self.k_out

        u = model(x)
        Du = derivative(u, x, 0)
        

        residual = Du
        residual -= 1j * k_out * u
        return residual
    
    def __call__(self, model: nn.Module, weighted: bool=False):
        """Return norm of residuals

        Args:
            model (nn.Module): differentiable model function
            weighted (bool): whether to multiply by the weight

        Returns:
            torch.tensor: result of shape (1,)
        """
        residual = self.get_pointwise_residual(model=model)
        if weighted:
            residual *= self.weight
        return residual

    