import torch
from torch import nn


class HardConstraint(nn.Module):
    def __init__(self, x, x0, forced_output):
        super().__init__()

        self.x = torch.tensor(x, requires_grad=False).view(-1, 1)
        self.x0 = torch.tensor(x0, requires_grad=False).view(-1, 1)
        self.forced_output = torch.tensor(forced_output, requires_grad=False).view(-1, 1)
        pass

    def forward(self, out):
        out = out * torch.atan(self.x-self.x0) + self.forced_output
        return out

