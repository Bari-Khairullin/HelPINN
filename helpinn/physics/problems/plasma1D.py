import numpy as np
from typing import Tuple
from helpinn.utils.dtypes import *

import matplotlib.pyplot as plt
import scienceplots # type: ignore
plt.style.use(['science', 'no-latex'])

class Plasma1D:
    def __init__(
        self,
        eps_plasma: float,
        L: float,
        z_phys: Tuple[float, float],
        z_plasma: Tuple[float, float]=None,
        z_smoothing: Tuple[float, float]=None,
        wave_type: str='s',
        theta: float=0,
        densify: float=1,
        strat: str='linear',
        amount_pts: int=None
    ) -> None:
        '''
        input:
            eps_plasma      (complex):    permittivity value
            L               (float):    incoming wavelength
            z_phys          (tuple):    range of simulation
            z_plasma        (tuple):    range of constant permittivity
            z_smoothing     (tuple):    [start, finish] of linear growth/decrease of permittivity
            wave_type       (str, optional):      's' or 'p' wave polarization
            theta           (float, optional):    angle of incidence
            densify         (float, optional):    coefficient to increase amount of points
            strat           (str, optional):      how to sample points
        output:
            pass
        '''
        self.eps_plasma = eps_plasma
        self.L = L
        self.z_phys = z_phys

        if z_plasma is None:
            z_plasma = z_phys
        self.z_plasma = z_plasma

        if z_smoothing is None:
            z_smoothing = z_plasma
        self.z_smoothing = z_smoothing

        self.densify = densify

        assert z_phys[0] <= z_smoothing[0]
        assert z_smoothing[0] <= z_plasma[0]
        assert z_plasma[0] < z_plasma[1]
        assert z_plasma[1] <= z_smoothing[1]
        assert z_smoothing[1] <= z_phys[1]
        assert L != 0
        assert densify >= 1.
        assert isinstance(eps_plasma, (int, float, complex))

        k_L = 2 * np.pi / L
        sim_size = z_phys[1] - z_phys[0]
        max_eps = max(1, np.sqrt(np.abs(eps_plasma)))
        if amount_pts is None:
            amount_pts = int(
                np.abs(k_L) * max_eps * sim_size * densify
            )
        dz = sim_size / amount_pts

        self.k_L = k_L
        self.sim_size = sim_size
        self.max_eps = max_eps
        self.amount_pts = amount_pts
        self.dz = dz
        self.z, self.eps = self.sample_problem_vecs(strat)
        self.k2 = self.eps * k_L**2
        self.wave_type = wave_type
        self.theta = theta

        self.x, self.k2_angle = self.adjust_polarization_angle()
        pass
    
    def sample_z(self, z0, z1, amount_pts, strat):
        if strat=='linear':
            z = np.linspace(
                z0, z1, amount_pts, dtype=np_float
            )
        elif strat=='uniform':
            z = np.random.uniform(
                z0, z1, amount_pts
            ).astype(np_float)
            z = np.sort(z)
        else:
            raise ValueError('No such strategy. Implemented: linear, uniform')
        return z

    def sample_problem_vecs(self, strat):
        
        z0, z1 = self.z_phys
        amount_pts = self.amount_pts
        z_smoothing = self.z_smoothing
        z_plasma = self.z_plasma
        eps_plasma = self.eps_plasma
        
        z = self.sample_z(z0, z1, amount_pts, strat)
        
        eps = np.zeros(len(z), dtype=np_complex)

        mask = z <= z_smoothing[0]
        eps[mask] += 1

        mask = (z > z_smoothing[0]) * (z <= z_plasma[0])
        eps[mask] += 1 + (
            (eps_plasma - 1)
            * (z[mask] - z_smoothing[0])
            / (z_plasma[0] - z_smoothing[0])
        )

        mask = (z > z_plasma[0]) * (z < z_plasma[1])
        eps[mask] += eps_plasma

        mask = (z >= z_plasma[1]) * (z < z_smoothing[1])
        eps[mask] += eps_plasma + (
            (1 - eps_plasma)
            * (z[mask] - z_plasma[1])
            / (z_smoothing[1] - z_plasma[1])
        )

        mask = z >= z_smoothing[1]
        eps[mask] += 1

        return (z.astype(np_float), eps.astype(np_complex))
    
    def sample_BC(self, strat, side):
        if side == 'left':
            z0 = self.z_phys[0]
            z1 = self.z_smoothing[0]
        elif side == 'right':
            z0 = self.z_smoothing[1]
            z1 = self.z_phys[1]
        else:
            raise ValueError("Put side = 'left' or 'right'")
        k_L = self.k_L
        dz = self.dz
        if z0 == z1:
            z = np.array([z0], dtype=np_float)
            eps = np.ones_like(z, dtype=np_complex)
            k = eps * k_L
            return (z.astype(np_float), k.astype(np_complex))
        
        amount_pts = int((z1 - z0) / dz)
        z = self.sample_z(z0, z1, amount_pts, strat)
        eps = np.ones_like(z, dtype=np_complex)
        k = eps * k_L
        return (z.astype(np_float), k.astype(np_complex))
    
    def adjust_polarization_angle(self):
        wave_type = self.wave_type
        theta = self.theta
        k2 = self.k2
        eps = self.eps
        k_L = self.k_L
        z = self.z

        kappa2 = k_L**2 * eps[0] * np.sin(theta)**2
        k2_angle = k2 - kappa2

        if wave_type == 's':
            x = z
        elif wave_type == 'p':
            x = [z[0].item()]
            for i in range(len(z) - 1):
                x.append(x[i] + eps[i] * (z[i+1] - z[i]))
            x = np.array(x)
        
        return x, k2_angle

    def plot_field(self, z, field, reimag=False, abs=True):
        if isinstance(field, torch.Tensor):
            field = field.detach().cpu()
            z = z.detach().cpu()
            pass
        eps_plasma = self.eps_plasma
        z_smoothing = self.z_smoothing
        z_plasma = self.z_plasma
        L = self.L
        if abs:
            plt.figure(figsize=(10, 3))
            plt.plot(
                z,
                np.abs(field),
                label=r"$|u(z)|, \lambda_{plasma}=$" + f"{L}" + r"$\mu$",
                lw=0.3,
                c="green",
            )
            plt.axvline(z_smoothing[0], c="orange", ls="--", label="smoothing")
            plt.axvline(z_smoothing[1], c="orange", ls="--")
            plt.axvline(z_plasma[0], c="red", ls="--", label=f"eps={eps_plasma}")
            plt.axvline(z_plasma[1], c="red", ls="--")

            plt.xlabel(r"$z, \mu$")
            plt.legend()
            plt.show()

        if reimag:
            plt.figure(figsize=(10, 3))
            plt.plot(z, field.real, lw=0.7, label="$Re(u)$")
            plt.plot(z, field.imag, lw=0.7, ls="--", label="$Im(u)$")

            plt.title("Real and imaginary parts of field")
            plt.xlabel(r"$z, \mu$")
            plt.legend()
            plt.show()
        pass