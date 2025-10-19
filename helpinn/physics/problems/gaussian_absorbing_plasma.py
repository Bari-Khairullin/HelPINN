from __future__ import annotations

from typing import Tuple

import numpy as np

from helpinn.utils.dtypes import np_complex

from .base_plasma import BasePlasma1DProfile


class GaussianAbsorbingPlasmaProfile(BasePlasma1DProfile):
    """Plasma slab with Gaussian real-index bump and absorbing halo."""

    def __init__(
        self,
        L: float,
        z_phys: Tuple[float, float],
        eps_background: complex = 1.0 + 0j,
        real_peak: float = 3.0,
        imag_peak: float = 0.5,
        sigma: float = 0.3,
        **kwargs,
    ) -> None:
        self.eps_background = complex(eps_background)
        self.real_peak = real_peak
        self.imag_peak = imag_peak
        self.sigma = sigma
        self.center = 0.5 * (z_phys[0] + z_phys[1])
        super().__init__(L=L, z_phys=z_phys, **kwargs)

    def estimate_eps_scale(self) -> float:
        return max(np.sqrt(np.abs(self.eps_background)), np.sqrt(np.abs(self.real_peak)))

    def build_eps_profile(self, z: np.ndarray) -> np.ndarray:
        gaussian = np.exp(-((z - self.center) ** 2) / (2 * self.sigma**2))
        real_part = self.eps_background + (self.real_peak - self.eps_background.real) * gaussian
        imag_part = self.imag_peak * np.exp(-((z - self.center) ** 2) / (self.sigma**2))
        return (real_part + 1j * imag_part).astype(np_complex)
