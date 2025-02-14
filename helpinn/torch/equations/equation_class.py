import torch
from torch import nn
from abc import ABC, abstractmethod
class Equation(ABC):
    """All equations in the project are subclasses
    of this class.
    """
    def __init__(
            self,
            name: str,
            norm: callable,
            weight: float
    ):
        """
        Args:
            name (str):
                is needed to store losses or to get from Dataset
            norm (callable):
                The residual of an equation will be measured
                by this norm. Should contatin only the operations
                handled by the torch computational graph.
                E.g. Lp norm written in a propper way.
            weight (float):
                norm of residual will be multiplied
                by this weight. Is needed for 
                adaptive weighting.
        """
        self.name = name
        self.norm = norm
        self.weight = weight
        pass

    def __call__(self, model: nn.Module, weighted=False):
        """Return norm of residuals.
        get_pointwise_residual is specified
        by the subclass of Equation class.

        Args:
            model (nn.Module): differentiable model function
            weighted (bool): whether to multiply by the weight

        Returns:
            torch.tensor: result of shape (1,)
        """
        residual = self.get_pointwise_residual(model=model)
        norm = self.norm(residual)
        if weighted:
            norm *= self.weight
        return norm
    
    @abstractmethod
    def get_pointwise_residual(self):
        pass

