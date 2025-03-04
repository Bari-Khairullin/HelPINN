import torch
import torch.nn as nn
from helpinn.utils.dtypes import *

class FourierFeatures(nn.Module):
    """Class to add fourier features
    with fixed weights (no biases)
    """
    def __init__(
            self,
            input_dim: int,
            fourier_dim: int,
            mean: float,
            std: float,
            dtype=torch_float
    ):
        """
        Args:
            input_dim (int): number of model inputs
            fourier_dim (int):
                fourier dimension.
                the amount of coefficients generated
                is (input_dim, fourier_dim).
                fourier_feat = [sin(x@fea), cos(x@fea)],
                so input is increased by 2*fourier_dim.
            mean (float): mean for torch.normal sampling
            std (float): std for torch.normal sampling
        """
        super().__init__()
        self.dtype = dtype
        self.frequencies = nn.Parameter(torch.normal(
                mean, std,
                (input_dim, fourier_dim),
                dtype=dtype
            ), requires_grad=False)
        self.fourier_dim = fourier_dim
        self.out_dim = input_dim + 2 * self.fourier_dim
        pass

    def __call__(self, x):
        x = x.type(self.dtype)
        fourier_features = torch.cat([
            torch.sin(x @ self.frequencies),
            torch.cos(x @ self.frequencies)
        ], dim=-1)
        x = torch.cat((x, fourier_features), dim=-1)
        return x
