import torch
class Equation:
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

    def __call__(self, residual: torch.tensor):
        """Handle weighting and norm

        Args:
            residual (torch.tensor):
                Tensor of shape (n_samples, 1)
                of deviations of the equation from
                being zero
        Returns:
            torch.tensor: resulting weight*norm(residual)
        """
        return self.weight * self.norm(residual)
