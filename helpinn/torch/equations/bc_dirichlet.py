import torch
from helpinn.torch.equations import Equation

class ZeroBC(Equation):
    def __init__(self, name, norm, weight, x0=0., device='cpu'):
        super().__init__(name, norm, weight)
        self.x0 = torch.tensor(x0, requires_grad=True, device=device).view(-1, 1)
        pass
    def get_pointwise_residual(self, model):
        x0 = self.x0
        u0 = model(x0)
        residual = u0
        return residual