import numpy as np
from typing import Tuple
from helpinn.utils.dtypes import *

import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science', 'no-latex'])

class Plasma1D:
    def __init__(
        self,
        eps_plasma: float,
        L: float,
        x_phys: Tuple[float, float],
        x_plasma: Tuple[float, float]=None,
        x_smoothing: Tuple[float, float]=None,
        densify: float=1,
        strat: str='linear',
        amount_pts: int=None,
        k_zero_margin: float=1e-8
    ) -> None:
        '''
        input:
            eps_plasma      (complex):    permittivity value
            L               (float):    incoming wavelength
            x_phys          (tuple):    range of simulation
            x_plasma        (tuple):    range of constant permittivity
            x_smoothing     (tuple):    [start, finish] of linear growth/decrease of permittivity
            densify         (float):    coefficient to increase amount of points
            strat           (str):      how to sample points
            k_zero_margin   (float):    minimal absolute value of k before rounding to zero
        output:
            pass
        '''
        self.eps_plasma = eps_plasma
        self.L = L
        self.x_phys = x_phys

        if x_plasma is None:
            x_plasma = x_phys
        self.x_plasma = x_plasma

        if x_smoothing is None:
            x_smoothing = x_plasma
        self.x_smoothing = x_smoothing

        self.k_zero_margin = k_zero_margin
        self.densify = densify

        assert x_phys[0] <= x_smoothing[0]
        assert x_smoothing[0] <= x_plasma[0]
        assert x_plasma[0] < x_plasma[1]
        assert x_plasma[1] <= x_smoothing[1]
        assert x_smoothing[1] <= x_phys[1]
        assert L != 0
        assert densify >= 1.
        assert isinstance(eps_plasma, (int, float, complex))

        k_L = 2 * np.pi / L
        sim_size = x_phys[1] - x_phys[0]
        max_eps = max(1, np.sqrt(np.abs(eps_plasma)))
        if amount_pts is None:
            amount_pts = int(
                k_L * max_eps * sim_size * densify
            )
        dx = sim_size / amount_pts

        self.k_L = k_L
        self.sim_size = sim_size
        self.max_eps = max_eps
        self.amount_pts = amount_pts
        self.dx = dx
        self.x, self.k2 = self.sample_problem_vecs(strat)
        pass
    
    def sample_x(self, x0, x1, amount_pts, strat):
        if strat=='linear':
            x = np.linspace(
                x0, x1, amount_pts, dtype=np_float
            )
        elif strat=='uniform':
            x = np.random.uniform(
                x0, x1, amount_pts
            ).astype(np_float)
            x = np.sort(x)
        else:
            raise ValueError('No such strategy. Implemented: linear, uniform')
        return x

    def sample_problem_vecs(self, strat):
        
        x0, x1 = self.x_phys
        amount_pts = self.amount_pts
        x_smoothing = self.x_smoothing
        x_plasma = self.x_plasma
        eps_plasma = self.eps_plasma
        k_L = self.k_L
        
        x = self.sample_x(x0, x1, amount_pts, strat)
        
        eps = np.zeros(len(x), dtype=np_complex)

        mask = x <= x_smoothing[0]
        eps[mask] += 1

        mask = (x > x_smoothing[0]) * (x <= x_plasma[0])
        eps[mask] += 1 + (
            (eps_plasma - 1)
            * (x[mask] - x_smoothing[0])
            / (x_plasma[0] - x_smoothing[0])
        )

        mask = (x > x_plasma[0]) * (x < x_plasma[1])
        eps[mask] += eps_plasma

        mask = (x >= x_plasma[1]) * (x < x_smoothing[1])
        eps[mask] += eps_plasma + (
            (1 - eps_plasma)
            * (x[mask] - x_plasma[1])
            / (x_smoothing[1] - x_plasma[1])
        )

        mask = x >= x_smoothing[1]
        eps[mask] += 1

        k2 = eps * k_L**2
        return (x.astype(np_float), k2.astype(np_complex))
    
    def sample_BC(self, strat, side):
        if side == 'left':
            x0 = self.x_phys[0]
            x1 = self.x_smoothing[0]
        elif side == 'right':
            x0 = self.x_smoothing[1]
            x1 = self.x_phys[1]
        else:
            raise ValueError("Put side = 'left' or 'right'")
        k_L = self.k_L
        dx = self.dx
        if x0 == x1:
            x = np.array([x0], dtype=np_float)
            eps = np.ones_like(x, dtype=np_complex)
            k = eps * k_L
            return (x.astype(np_float), k.astype(np_complex))
        
        amount_pts = int((x1 - x0) / dx)
        x = self.sample_x(x0, x1, amount_pts, strat)
        eps = np.ones_like(x, dtype=np_complex)
        k = eps * k_L
        return (x.astype(np_float), k.astype(np_complex))
    
    def plot_field(self, x, field, reimag=False, abs=True):
        if isinstance(field, torch.Tensor):
            field = field.detach().cpu()
            x = x.detach().cpu()
            pass
        eps_plasma = self.eps_plasma
        x_smoothing = self.x_smoothing
        x_plasma = self.x_plasma
        L = self.L
        if abs:
            plt.figure(figsize=(10, 3))
            plt.plot(
                x,
                np.abs(field),
                label=r"$|u(x)|, \lambda_{plasma}=$" + f"{L}" + r"$\mu$",
                lw=0.3,
                c="green",
            )
            plt.axvline(x_smoothing[0], c="orange", ls="--", label="smoothing")
            plt.axvline(x_smoothing[1], c="orange", ls="--")
            plt.axvline(x_plasma[0], c="red", ls="--", label=f"eps={eps_plasma}")
            plt.axvline(x_plasma[1], c="red", ls="--")

            plt.xlabel(r"$x, \mu$")
            plt.legend()
            plt.show()

        if reimag:
            plt.figure(figsize=(10, 3))
            plt.plot(x, field.real, lw=0.7, label="$Re(u)$")
            plt.plot(x, field.imag, lw=0.7, ls="--", label="$Im(u)$")

            plt.title("Real and imaginary parts of field")
            plt.xlabel(r"$x, \mu$")
            plt.legend()
            plt.show()
        pass