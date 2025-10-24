from __future__ import annotations

from typing import Tuple

import numpy as np

from helpinn.utils.dtypes import np_complex

from .problem1d import Problem1D


class ReflectionlessPlasmaProfile(Problem1D):
    """Smooth hyperbolic-tangent transition designed to minimise reflections."""

    def __init__(
        self,
        transition_width: float = 0.5,
        **kwargs,
    ) -> None:
        self.transition_width = transition_width
        super().__init__(**kwargs)
        pass

    def _build_eps_profile(self) -> np.ndarray:
        width = self.transition_width
        center = 0.5 * (self.z_plasma[0] + self.z_plasma[1])
        z = self.z

        ramp = 0.5 * (1.0 + np.tanh((z - center) / width))
        sech = 1.0 / np.cosh((z - center) / width)

        eps = self.eps_plasma.real * ramp + 1j * self.eps_plasma.imag * (sech**2) + self.eps_in
        return eps.astype(np_complex)
