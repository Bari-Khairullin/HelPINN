import torch
import torch.nn as nn
from helpinn.utils.dtypes import *
from helpinn.torch.activations import *

class FNN(nn.Module):
    def __init__(
            self,
            input_dim: int = 1,
            hidden_layers: list = [16],
            activation_funcs: list = [nn.Tanh()],
            use_fourier_features: bool = False,
            fourier_dim: int = 8,
            mean_frequency: float = 0.0,
            std_frequency: float = 1.0,
            dtype=torch_float,
            device='cpu'
    ):
        super(FNN, self).__init__()
        assert len(hidden_layers) == len(activation_funcs)

        self.device = device
        self.use_fourier_features = use_fourier_features
        self.fourier_dim = fourier_dim
        self.mean_frequency = mean_frequency
        self.std_frequency = std_frequency
        self.dtype = dtype

        layers = []
        n_layers = len(hidden_layers)

        # Input-to-hidden
        input_size = input_dim + (fourier_dim * 2 if use_fourier_features else 0)
        layers.append(nn.Linear(input_size, hidden_layers[0], dtype=dtype))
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

        # Initialize Fourier frequencies once
        if use_fourier_features:
            self.frequencies = torch.normal(
                self.mean_frequency,
                self.std_frequency,
                (input_dim, self.fourier_dim)
            ).to(device)

    def fourier_features(self, x):
        # Use pre-defined frequencies
        fourier_features = torch.cat([
            torch.sin(x @ self.frequencies),
            torch.cos(x @ self.frequencies)
        ], dim=-1)
        return fourier_features

    def forward(self, x):
        if self.use_fourier_features:
            fourier_feats = self.fourier_features(x)
            x = torch.cat((x, fourier_feats), dim=-1)

        u = self.model(x.astype(self.dtype))
        if self.dtype == torch_float:
            u = torch.view_as_complex(u)
        return u
