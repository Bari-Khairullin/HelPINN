import torch
import torch.nn as nn
from helpinn.utils.dtypes import *
from helpinn.torch.activations import *
from helpinn.torch.models.fourier_features import FourierFeatures

class FNN(nn.Module):
    def __init__(
            self,
            input_dim: int = 1,
            hidden_layers: list = [16],
            activation_funcs: list = [nn.Tanh()],
            fourier: FourierFeatures = None,
            dtype=torch_float,
            device='cpu'
    ):
        super().__init__()
        assert len(hidden_layers) == len(activation_funcs)

        self.device = device
        self.dtype = dtype
        self.fourier = fourier
        if fourier is not None:
            fourier.to(device)
            input_dim += 2 * fourier.fourier_dim

        layers = []
        n_layers = len(hidden_layers)

        # Input-to-hidden
        layers.append(nn.Linear(input_dim, hidden_layers[0], dtype=dtype))
        layers.append(activation_funcs[0])

        # Hidden layers
        for n in range(n_layers - 1):
            layers.append(nn.Linear(hidden_layers[n], hidden_layers[n + 1], dtype=dtype))
            layers.append(activation_funcs[n + 1])

        # Output layer
        if dtype == torch_float:
            layers.append(nn.Linear(hidden_layers[-1], 2))
        elif dtype == torch_complex:
            layers.append(nn.Linear(hidden_layers[-1], 1))
        else:
            raise ValueError(f'Unknown dtype arg passed. Allowed: {torch_float, torch_complex}')

        # Store the model
        self.model = nn.Sequential(*layers).to(device)

    def forward(self, x):
        fourier = self.fourier
        if fourier is not None:
            x = fourier(x)

        u = self.model(x)
        if self.dtype == torch_float:
            u = torch.view_as_complex(u)
        return u.view(-1, 1)
