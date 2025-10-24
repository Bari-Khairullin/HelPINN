import torch
import torch.nn as nn  # type: ignore
from helpinn.utils.dtypes import *

class ViewComplex(nn.Module):
    """combine 2D float output
    to a single 1D complex output
    """
    def __init__(self):
        super().__init__()
        pass

    def __call__(self, u):
        n_samples, _ = u.shape
        # Use view_as_complex to convert to complex tensor
        u = torch.view_as_complex(u.view(n_samples, -1, 2))
        return u


class PlaneWaves1D(nn.Module):
    """Take 2D complex output
    and return Aexp(ikx)+Bexp(-ikx)
    """
    def __init__(self, kfunc: callable):
        """
        Args:
            kfunc (callable):
                differentiable torch function
                to generate k from x
        """
        super().__init__()
        self.kfunc = kfunc
        pass

    def __call__(self, u, x):
        k = self.kfunc(x)
        if u.dtype == torch_complex:
            A = u[:, [0]]
            B = u[:, [1]]
        elif u.dtype == torch_float:
            A = u[:, [0]] + 1j * u[:, [1]]
            B = u[:, [2]] + 1j * u[:, [3]]
        
        u = A * torch.exp(1j * k * x) + B * torch.exp(-1j * k * x)
        return u
