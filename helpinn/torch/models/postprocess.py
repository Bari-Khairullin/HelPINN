import torch
import torch.nn as nn
from helpinn.utils.dtypes import *

class ViewComplex(nn.Module):
    """combine 2D float output
    to a single 1D complex output
    """
    def __init__(self):
        super().__init__()
        pass

    def __call__(self, x):
        x = torch.view_as_complex(x).view(-1, 1)
        return x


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
        A = u[:, 0].view(-1, 1)
        B = u[:, 1].view(-1, 1)
        
        u = A * torch.exp(1j * k * x) + B * torch.exp(-1j * k * x)
        return u
