from __future__ import annotations

from typing import Tuple

import numpy as np

from helpinn.utils.dtypes import np_complex

from .base_plasma import BasePlasma1DProfile


class ReflectionlessPlasmaProfile(BasePlasma1DProfile):
    """Smooth hyperbolic-tangent transition designed to minimise reflections."""

    def __init__(
        self,
        L: float,
        z_phys: Tuple[float, float],
        eps_background: complex = 1.0 + 0j,
        eps_peak: complex = 4.0 + 0j,
        center: float | None = None,
        transition_width: float = 0.5,
        loss_peak: float = 0.2,
        **kwargs,
    ) -> None:
        if center is None:
            center = 0.5 * (z_phys[0] + z_phys[1])
        self.eps_background = complex(eps_background)
        self.eps_peak = complex(eps_peak)
        self.center = center
        self.transition_width = transition_width
        self.loss_peak = loss_peak
        super().__init__(L=L, z_phys=z_phys, **kwargs)

    def estimate_eps_scale(self) -> float:
        return max(np.sqrt(np.abs(self.eps_background)), np.sqrt(np.abs(self.eps_peak)))

    def build_eps_profile(self, z: np.ndarray) -> np.ndarray:
        width = self.transition_width
        center = self.center
        ramp = 0.5 * (1.0 + np.tanh((z - center) / width))
        sech = 1.0 / np.cosh((z - center) / width)
        real_part = self.eps_background + (self.eps_peak - self.eps_background) * ramp
        imag_part = self.loss_peak * (sech**2)
        return (real_part + 1j * imag_part).astype(np_complex)
