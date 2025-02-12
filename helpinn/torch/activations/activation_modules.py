import torch
import torch.nn as nn
import torch.nn.functional as F
from helpinn.utils.dtypes import*

class Sin(nn.Module):
    def __init__(self, beta=1):
        super().__init__()
        self.beta = beta
        pass
    def forward(self, x):
        return torch.sin(self.beta * x)
    
class CompactWave(nn.Module):
    def forward(self, x):
        return torch.exp(-torch.pow(x, 2)) * torch.sin(x)
    

class ABU(nn.Module):
    def __init__(
            self,
            functions=[
                Sin(), nn.Tanh(), nn.GELU(),
                nn.SiLU(), nn.Softplus()
            ]
    ):
        super().__init__()
        num_functions = len(functions)
        self.num_functions = num_functions
        self.alphas = nn.Parameter(torch.zeros(
            num_functions,
            dtype=torch_float,
            requires_grad=True
        ))  # Learnable parameters
        self.functions = functions

    def forward(self, x):
        # Compute G(alpha) using softmax
        G = F.softmax(self.alphas, dim=0)
        # Compute f(x)
        output = sum(G[i] * self.functions[i](x) for i in range(self.num_functions))
        return output