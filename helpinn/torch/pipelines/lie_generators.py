import torch

from helpinn.physics.problems import *
from helpinn.physics.solvers import LieGeneratorsSolver1D
from helpinn.torch.activations import *
from helpinn.torch.dataset import Dataset
from helpinn.torch.equations import *
from helpinn.torch.models import FNN, ViewComplex, FourierFeatures
from helpinn.torch.training import Trainer
from helpinn.torch.equations import Lp

class LieGeneratorsPINN(Trainer):
    def __init__(
            self,
            problem: Problem1D,
            u_true: np.array=None,
            e_true: np.array=None,
            model: nn.Module=None,
            device: str='cpu'
    ):
        x = torch.tensor(problem.x, requires_grad=True, device=device).view(-1, 1)
        k = torch.tensor(problem.k, requires_grad=False, device=device).view(-1, 1)
        dk = torch.tensor(problem.dk, requires_grad=False, device=device).view(-1, 1)

        train_eqns = []
        val_eqns = []

        train_eqns.append(Riccati(
            "RiccatiPDE", Lp(), 1, x, k, dk
        ))
        if e_true is not None:
            val_eqns.append(DataEqn(
                "RicattiData", Lp(), 1, x, e_true
            ))
        if u_true is not None:
            val_eqns.append(HelmholtzFromRicattiData(
                "HelmholtzData", Lp(), 1, problem, u_true
            ))
        train_ds = Dataset(train_eqns)
        val_ds = Dataset(val_eqns)

        if model is None:
            fourier_dim = 4
            input_dim = 1 + 2 * fourier_dim
            fourier_features = FourierFeatures(
                input_dim=1,
                fourier_dim=fourier_dim,
                mean=np.mean(np.abs(problem.k)),
                std=np.std(np.abs(problem.k))
            )
            fnn = FNN(
                input_dim=input_dim,
                output_dim=2,
                hidden_layers=[16, 16, 16, 16],
                activation_funcs=[ABU(), ABU(), ABU(), ABU()],
                dtype=torch_float
            )
            postprocess = ViewComplex()
            hardbc = HardConstraint(problem.x, 0.0, 0.0+0.0j)

            model = nn.Sequential(fourier_features, fnn, postprocess, hardbc).to(device)

        super().__init__(model)
        
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.device = device
        self.problem = problem
        self.e_true = e_true
        self.u_true = u_true
        self.e_to_u = lambda e: LieGeneratorsSolver1D().get_field_custom_e(e, x, k, dk)
        pass

    def solve(
            self,
            opt_steps=None,
            val_step: int=10
    ):
            if opt_steps is None:
                opt_steps = [
                    (torch.optim.Adam(self.model.parameters(), lr=1e-1, amsgrad=True), 1000),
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
        x = torch.tensor(x, requires_grad=False, device=self.device).view(-1, 1)
        with torch.no_grad():
            e_pred = self.model(x)
        u_pred = self.e_to_u(e_pred)
        return u_pred
