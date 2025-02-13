import torch

class Lp_norm:
    """Instances are callable.
    Relies on torch.linalg.norm,
    is needed to pass to the Equation
    """
    def __init__(self, p=2):
        self.p = p
        pass

    def __call__(self, x):
        result = torch.linalg.norm(
            x, ord=self.p
        )
        return result
