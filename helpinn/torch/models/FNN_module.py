import torch
import torch.nn as nn
from helpinn.utils.dtypes import *
from helpinn.torch.activations import *

class FNN(nn.Module):
    def __init__(
            self,
            input_dim: int = 1,
            output_dim: int = 1,
            hidden_layers: list = [16],
            activation_funcs: list = [nn.Tanh()],
            dtype = torch_float,
            return_inputs: bool=False
    ):
        super().__init__()
        assert len(hidden_layers) == len(activation_funcs)

        self.dtype = dtype
        self.return_inputs = return_inputs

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
        layers.append(nn.Linear(hidden_layers[-1], output_dim, dtype=dtype))

        # Store the model
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        u = self.model(x.type(self.dtype))
        if self.return_inputs:
            return u, x
        else:
            return u
