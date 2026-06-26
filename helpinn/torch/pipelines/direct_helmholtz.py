from helpinn.physics.problems.problem1d import Problem1D
import numpy as np

from helpinn.torch.equations import DataEqn, HelmholtzEqn, Lp, TBC_1D_Left, TBC_1D_Right
from helpinn.torch.dataset import Dataset
from helpinn.torch.models import FNN, ViewComplex
from helpinn.torch.activations import ABU
from helpinn.torch.training import Trainer
from helpinn.torch.models import FourierFeatures
from helpinn.utils.dtypes import torch_float
import torch
from torch import nn

class HelmholtzDirectPINN(Trainer):
    """Pipeline for solving Helmholtz equation directly via PINN."""
    def __init__(
            self,
            problem: Problem1D,
            u_true: np.array=None,
            boundary_thickness: float=None,
            model: nn.Module=None,
            device: str='cpu'
    ):
        bc_left_x, bc_left_k = problem.sample_BC('left', boundary_thickness)
        bc_right_x, bc_right_k = problem.sample_BC('right', boundary_thickness)

        bc_left_x = torch.tensor(bc_left_x, requires_grad=True, device=device).view(-1, 1)
        bc_left_k = torch.tensor(bc_left_k, requires_grad=False, device=device).view(-1, 1)
        bc_right_x = torch.tensor(bc_right_x, requires_grad=True, device=device).view(-1, 1)
        bc_right_k = torch.tensor(bc_right_k, requires_grad=False, device=device).view(-1, 1)

        x = torch.tensor(problem.x, requires_grad=True, device=device).view(-1, 1)
        k2 = torch.tensor(problem.k2_angle, requires_grad=False, device=device).view(-1, 1)

        train_eqns = []
        val_eqns = []

        train_eqns.append(HelmholtzEqn(
            "PDE", Lp(), 1, x, k2
        ))
        train_eqns.append(TBC_1D_Left(
            "TBC_inc", Lp(), 1, bc_left_x, bc_left_k, 1
        ))
        train_eqns.append(TBC_1D_Right(
            "TBC_out", Lp(), 1, bc_right_x, bc_right_k
        ))

        if u_true is not None:
            u_true = torch.tensor(u_true, requires_grad=False, device=device).view(-1, 1)
            val_eqns.append(DataEqn(
                "Data", Lp(), 1, x, u_true
            ))

        val_ds = Dataset(val_eqns)
        train_ds = Dataset(train_eqns)

        if model is None:
            fourier_dim = 4
            input_dim = 1 + 2 * fourier_dim
            fourier_features = FourierFeatures(
                input_dim=1,
                fourier_dim=fourier_dim,
                mean=np.mean(np.abs(problem.k_angle)),
                std=np.std(np.abs(problem.k_angle))
            )
            fnn = FNN(
                input_dim=input_dim,
                output_dim=2,
                hidden_layers=[16, 16, 16, 16],
                activation_funcs=[ABU(), ABU(), ABU(), ABU()],
                dtype=torch_float
            )
            postprocess = ViewComplex()

            model = nn.Sequential(fourier_features, fnn, postprocess).to(device)

        super().__init__(model)
        
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.device = device
        self.problem = problem
        pass

    def solve(
            self,
            opt_steps=None,
            val_step: int=10
    ):
        if opt_steps is None:
            opt_steps = [
                (torch.optim.Adam(self.model.parameters(), lr=1e-1, amsgrad=True), 500),
                (torch.optim.LBFGS(self.model.parameters(), lr=1e-1), 100)
            ]

        super().fit(
            opt_steps=opt_steps,
            train_ds=self.train_ds,
            val_ds=self.val_ds,
            val_step=val_step
        )
        pass

    def field(self, x: torch.Tensor=None) -> torch.Tensor:
        """Predict the field at given locations x.

        Args:
            x (torch.Tensor): Locations to predict the field at.

        Returns:
            torch.Tensor: Predicted field values at locations x.
        """
        x = self.problem.x if x is None else x
        x = torch.tensor(x, requires_grad=True, device=self.device).view(-1, 1)
        with torch.no_grad():
            u_pred = self.model(x)
        return u_pred

