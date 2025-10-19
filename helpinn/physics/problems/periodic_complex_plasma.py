from __future__ import annotations

from typing import Tuple

import numpy as np

from helpinn.utils.dtypes import np_complex

from .base_plasma import BasePlasma1DProfile


class PeriodicComplexPlasmaProfile(BasePlasma1DProfile):
    """Periodic modulation of both real and imaginary index components."""

    def __init__(
        self,
        L: float,
        z_phys: Tuple[float, float],
        eps_background: complex = 1.5 + 0.0j,
        real_contrast: float = 0.6,
        imag_contrast: float = 0.2,
        periods: int = 3,
        phase_shift: float = 0.0,
        **kwargs,
    ) -> None:
        self.eps_background = complex(eps_background)
        self.real_contrast = real_contrast
        self.imag_contrast = imag_contrast
        self.periods = periods
        self.phase_shift = phase_shift
        super().__init__(L=L, z_phys=z_phys, **kwargs)

    def estimate_eps_scale(self) -> float:
        max_real = np.abs(self.eps_background.real) + np.abs(self.real_contrast)
        max_imag = np.abs(self.eps_background.imag) + np.abs(self.imag_contrast)
        return max(np.sqrt(max_real), np.sqrt(max_imag))

    def build_eps_profile(self, z: np.ndarray) -> np.ndarray:
        z0, z1 = self.z_phys
        total_length = z1 - z0
        omega = 2 * np.pi * self.periods / total_length
        base_phase = omega * (z - z0) + self.phase_shift
        real_part = self.eps_background.real + self.real_contrast * np.sin(base_phase)
        imag_part = self.eps_background.imag + self.imag_contrast * np.cos(base_phase)
        return (real_part + 1j * imag_part).astype(np_complex)
