from __future__ import annotations

from typing import Tuple
from dataclasses import dataclass

import numpy as np

from helpinn.utils.dtypes import np_complex

from .problem1d import Problem1D

@dataclass
class PiecewiseLinearPlasmaProfile(Problem1D):
    """Three-region plasma with linear ramps ensuring continuity."""
    def __post_init__(self) -> None:
        super(PiecewiseLinearPlasmaProfile, self).__post_init__()
        pass

    def _build_eps_profile(self) -> np.ndarray:
        z = self.z
        eps = np.zeros_like(z, dtype=np_complex)
        eps += self.eps_plasma
        return eps.astype(np_complex)
    
    def _decorate_field_plot(self, ax):  
        zs0, zs1 = self.z_smoothing
        zp0, zp1 = self.z_plasma
        ax.axvline(zs0, c="orange", ls="--", label="smoothing")
        ax.axvline(zs1, c="orange", ls="--")
        ax.axvline(zp0, c="red", ls="--", label=f"eps={self.eps_plasma}")
        ax.axvline(zp1, c="red", ls="--")
        ax.legend()
        pass

