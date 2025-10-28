from __future__ import annotations

from typing import Tuple
from dataclasses import dataclass

import numpy as np

from helpinn.utils.dtypes import np_complex

from .problem1d import Problem1D

@dataclass
class GaussianAbsorbingPlasmaProfile(Problem1D):
    """Plasma slab with Gaussian real-index bump and absorbing halo."""

    sigma: float = 0.3
    def __post_init__(self) -> None:
        super(GaussianAbsorbingPlasmaProfile, self).__post_init__()
        pass

    def _build_eps_profile(self) -> np.ndarray:
        z = self.z
        eps_plasma = self.eps_plasma
        real_peak = eps_plasma.real
        imag_peak = eps_plasma.imag
        center = 0.5 * (self.z_plasma[0] + self.z_plasma[1])
        sigma = self.sigma

        gaussian = np.exp(-((z - center) ** 2) / (2 * sigma**2))

        eps = real_peak * gaussian + 1j * imag_peak * gaussian + self.eps_in
        return eps.astype(np_complex)
