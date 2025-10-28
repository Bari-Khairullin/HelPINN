from __future__ import annotations

from typing import Tuple
from dataclasses import dataclass

import numpy as np

from helpinn.utils.dtypes import np_complex

from .problem1d import Problem1D

@dataclass
class PeriodicComplexPlasmaProfile(Problem1D):
    """Periodic modulation of both real and imaginary index components."""

    periods: int = 3
    def __post_init__(self) -> None:
        super(PeriodicComplexPlasmaProfile, self).__post_init__()
        pass

    def _decorate_field_plot(self, ax):
        zs0, zs1 = self.z_smoothing
        zp0, zp1 = self.z_plasma
        ax.axvline(zs0, c="orange", ls="--", label="smoothing")
        ax.axvline(zs1, c="orange", ls="--")
        ax.axvline(zp0, c="red", ls="--", label="periodic core")
        ax.axvline(zp1, c="red", ls="--")
        ax.legend()
        pass
    
    def _build_eps_profile(self) -> np.ndarray:
        z = self.z
        total_length = self.z_plasma[1] - self.z_plasma[0]
        omega = 2 * np.pi * self.periods / total_length
        base_phase = omega * (z - self.z_plasma[0])

        real_mod = self.eps_in.real + self.eps_plasma.real * np.sin(base_phase)
        imag_mod = self.eps_in.imag + self.eps_plasma.imag * np.cos(base_phase)

        eps = real_mod + 1j * imag_mod
        return eps.astype(np_complex)
