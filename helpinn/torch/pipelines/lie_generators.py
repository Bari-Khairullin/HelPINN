import numpy as np
import torch
from torch import nn

from helpinn.torch.dataset import Dataset
from helpinn.torch.equations import Lp, Riccati, ZeroBC, reconstruct_field
from helpinn.torch.models import FNN, FourierFeatures, ViewComplex
from helpinn.torch.training import Trainer


class LieGeneratorsPINN(Trainer):
    """Train a reflection ratio in a constant carrier basis with equal exteriors."""

    def __init__(self, problem, model=None, device="cpu"):
        if problem.wave_type != "s" or not np.isclose(
            problem.k2_angle[0], problem.k2_angle[-1]
        ):
            raise ValueError("Lie/Riccati requires TE and equal exterior wavenumbers.")
        self.carrier = float(np.sqrt(problem.k2_angle[0]).real)
        if self.carrier <= 0:
            raise ValueError("Lie/Riccati requires a propagating exterior.")
        self.device = device
        self.problem = problem
        y = torch.tensor(
            problem.x[-1] - problem.x[::-1].copy(), device=device, requires_grad=True
        ).reshape(-1, 1)
        contrast = self._contrast(problem.k2_angle)
        self.train_ds = Dataset([
            Riccati("PDE", Lp(), 1, y, contrast[:, None], self.carrier),
            ZeroBC("TBC_out", Lp(), 10, device=device),
        ])
        if model is None:
            features = FourierFeatures(1, 4, self.carrier, self.carrier / 4)
            model = nn.Sequential(
                features,
                FNN(features.out_dim, 2, [16] * 4, [nn.Tanh() for _ in range(4)]),
                ViewComplex(),
            )
        super().__init__(model.to(device))

    def _contrast(self, k2):
        return torch.as_tensor(
            (k2[::-1].copy() - self.carrier**2) / (2 * self.carrier),
            dtype=torch.complex64,
            device=self.device,
        )

    def solve(self, opt_steps=None, val_step=10):
        if opt_steps is None:
            opt_steps = [
                (torch.optim.Adam(self.model.parameters(), lr=1e-2), 500),
                (torch.optim.LBFGS(self.model.parameters(), lr=0.1), 100),
            ]
        self.fit(opt_steps, self.train_ds, val_step=val_step)

    @torch.no_grad()
    def scattering(self, x, k2):
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        y = x[-1] - x.flip(0)
        ratio = self.model(y[:, None]).flatten()
        field, reflection, forward = reconstruct_field(
            y, self._contrast(k2), self.carrier, ratio
        )
        return field, reflection, forward * (1 + ratio[0])

    def field(self, x=None):
        if x is None:
            return self.scattering(self.problem.x, self.problem.k2_angle)[0]
        if np.iscomplexobj(self.problem.x):
            raise ValueError("An explicit field grid requires real coordinates.")
        x = np.asarray(x)
        k2 = np.interp(x, self.problem.x, self.problem.k2_angle)
        return self.scattering(x, k2)[0]
