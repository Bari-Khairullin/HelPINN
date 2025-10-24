import torch
from helpinn.utils.dtypes import *

class LieGeneratorsSolver1D:
    def __init__(
        self,
        x_grid: torch.Tensor,
        k_grid: torch.Tensor,
        dk_grid: torch.Tensor,
        dtype=torch_complex
    ):
        """
        Args:
        x_grid (torch.Tensor): domain
        k_grid (torch.Tensor): wavenumber
        dk_grid (torch.Tensor): derivative of wavenumber
        dtype (_type_, optional): Defaults to torch_complex.
        """
        self.x_grid = x_grid #reverting makes equations more convenient
        self.k_grid = k_grid.flip([0]) #reverting makes equations more convenient
        self.dk_grid = dk_grid.flip([0])
        self.dtype = dtype
        pass

    def _store_e(self) -> torch.Tensor:
        """Integrate   e' = a(x)(1 - e**2) + L(x)e   with
            a(x) = k'(x) / (2 k(x)),
            L(x) = -2 i k(x).

        Stores:
            torch.Tensor: Solution to the Riccati equation
        """
        x_grid = self.x_grid
        k_grid = self.k_grid
        dk_grid = self.dk_grid
        dtype = self.dtype

        assert x_grid.numel() == k_grid.numel() == dk_grid.numel()

        e = torch.empty_like(k_grid, dtype=dtype)
        e[0] = torch.tensor(0.0, dtype=dtype)

        for n in range(len(x_grid) - 1):
            dx = x_grid[n + 1] - x_grid[n]
            k  = k_grid[n]
            kp = dk_grid[n]

            E = torch.exp(-2j*k*dx)
            Q = 1/2 * torch.log(k_grid[n+1]/k_grid[n])
            e[n+1] = E*torch.tanh(torch.atanh(e[n])+Q)

            # --- Previous explicit Lie step retained for reference ---
            # if 2*k.abs() < 1e-12:
            #     a = kp / 1e-12
            # else:
            #     a = kp / (2 * k)
            # L = -2j * k
            # expLdx = torch.exp(L * dx)
            # e[n + 1] = (e[n] + a * dx) / (1 - e[n] * a * dx) * expLdx
            # --- End of previous solver ---
            

            # k_safe = torch.where(
            #     k.abs() < 1e-12,
            #     torch.full_like(k, 1e-12),
            #     k
            # )

            # a = (kp / (2.0 * k_safe)).to(dtype)
            # L = (-2j * k).to(dtype)
            # h = dx.to(dtype)

            # s = 0.5 * h * L
            # theta_sq = 0.25 * h * h * (a * a + (L * L) / 4.0)
            # den = 1 - theta_sq
            # den = torch.where(den.abs() < 1e-12, 1e-12, den)
            # inv_den = 1.0 / den

            # a_m = (1 + s + theta_sq) * inv_den
            # b_m = (h * a) * inv_den
            # c_m = b_m
            # d_m = (1 - s + theta_sq) * inv_den

            # e[n + 1] = (a_m * e[n] + b_m) / (c_m * e[n] + d_m)

        self.e = e
        pass
    
    def get_h(self, e: torch.Tensor) -> torch.Tensor:
        """Integrate h'=ik-k'/(2k) * e

        Args:
            e (torch.Tensor): solution to Riccati

        Returns:
            torch.Tensor: h
        """
        x_grid = self.x_grid
        k_grid = self.k_grid
        dk_grid = self.dk_grid
        dtype = self.dtype

        dx = x_grid[1] - x_grid[0]
        dh = 1j * k_grid - dk_grid / (2 * k_grid) * e
        h = torch.zeros_like(dh, dtype=dtype)
        h[1:] = torch.cumsum(0.5 * (dh[:-1] + dh[1:]) * dx, dim=0)
        
        self.h = h
        return h

    def _store_h(self) -> torch.Tensor:
        """
        Stores:
            torch.Tensor: Solution to the equation
        """
        self.h = self.get_h(self.e)
        pass

    # NOTE: works for continuous k only
    def get_evolution_operator(self, e: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Calculate U=exp(eE)exp(hH)
        which is an evolution operator
        for right-traversing wave.

        Returns:
            torch.Tensor:
                (n_points, 2, 2) set of evolution operators U.
                (A,B)^T (x) = U(x) (0, 1)^T
        """
        Ue = torch.tensor([
            [
                [1, e_],
                [0j, 1]
            ]
            for e_ in e
        ])

        hmax = h.real.abs().max()
        Uh = torch.tensor([
            [
                [torch.exp(h_-hmax), 0],
                [0j, torch.exp(-h_-hmax)]
            ]
            for h_ in h
        ])

        evolution = Ue @ Uh
        return evolution

    def _store_evolution_operator(self) -> torch.Tensor:
        e = self.e
        h = self.h
        self.evolution = self.get_evolution_operator(e, h)
        pass
    
    
    def get_field_from_evolution(self, evolution):
        k_grid = self.k_grid
        Y = evolution[:,:, 1]
        Y = Y / Y[-1, 1]
        field = (Y[:, 0] + Y[:, 1]) / torch.sqrt(k_grid).flatten()
        return field.flip([0])
    
    def get_field_custom_e(self, e):
        h = self.get_h(e)
        evolution = self.get_evolution_operator(e, h)
        field = self.get_field_from_evolution(evolution)
        return field
    
    def _store_field(self):
        evolution = self.evolution
        self.field = self.get_field_from_evolution(evolution)
        pass

    def solve(self):
        self._store_e()
        self._store_h()
        self._store_evolution_operator()
        self._store_field()
        pass
