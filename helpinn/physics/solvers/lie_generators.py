import torch
from helpinn.utils.dtypes import *
from helpinn.physics.problems import Problem1D

class LieGeneratorsSolver1D:
    def __init__(self, problem: Problem1D=None):
        """
        Args:
        problem(Problem1D): problem to be solved
        """

        if problem is not None:
            x = torch.tensor(problem.x).view(-1, 1)
            k = torch.tensor(problem.k).view(-1, 1)
            dk = torch.tensor(problem.dk).view(-1, 1)
            self.problem = problem
            self.x = x.detach().cpu().clone()
            self.k = k.detach().cpu().clone().flip([0]) #reverting makes equations more convenient
            self.dk = dk.detach().cpu().clone().flip([0])
        pass

    def _store_e(self) -> torch.Tensor:
        """Integrate   e' = a(x)(1 - e**2) + L(x)e   with
            a(x) = k'(x) / (2 k(x)),
            L(x) = -2 i k(x).

        Stores:
            torch.Tensor: Solution to the Riccati equation
        """
        x = self.x
        k = self.k
        dk = self.dk

        assert x.numel() == k.numel() == dk.numel()

        e = torch.empty_like(k)
        e[0] = torch.tensor(0.0)

        for n in range(len(x) - 1):
            dx = x[n + 1] - x[n]
            E = torch.exp(-2j*k[n]*dx)
            Q = 1/2 * torch.log(k[n+1]/k[n])
            e[n+1] = E*torch.tanh(torch.atanh(e[n])+Q)
        self.e = e
        pass
    
    def get_h(
            self,
            e: torch.Tensor,
            x: torch.Tensor=None,
            k: torch.Tensor=None,
            dk: torch.Tensor=None
    ) -> torch.Tensor:
        """Integrate h'=ik-k'/(2k) * e

        Args:
            e (torch.Tensor): solution to Riccati

        Returns:
            torch.Tensor: h
        """
        if x is None or k is None or dk is None:
            x = self.x
            k = self.k
            dk = self.dk

        dx = x[1] - x[0]
        dh = 1j * k - dk / (2 * k) * e
        h = torch.zeros_like(dh)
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
    
    
    def get_field_from_evolution(self, evolution, k=None):
        if k is None:
            k = self.k
        Y = evolution[:,:, 1]
        Y = Y / Y[-1, 1] * np.sqrt(k[-1])
        field = (Y[:, 0] + Y[:, 1]) / torch.sqrt(k).flatten()
        return field.flip([0])
    
    def get_field_custom_e(self, e, x=None, k=None, dk=None):
        e = e.detach().cpu().clone()
        x = torch.tensor(x).view(-1, 1) if x is not None else None
        k = torch.tensor(k).view(-1, 1) if k is not None else None
        dk = torch.tensor(dk).view(-1, 1) if dk is not None else None
        h = self.get_h(e, x, k, dk)
        evolution = self.get_evolution_operator(e, h)
        field = self.get_field_from_evolution(evolution, k)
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
