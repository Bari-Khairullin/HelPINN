from __future__ import annotations

from typing import Tuple

import numpy as np

from helpinn.utils.dtypes import np_complex

from .base_plasma import BasePlasma1DProfile


class PiecewiseLinearPlasmaProfile(BasePlasma1DProfile):
    """Three-region plasma with linear ramps ensuring continuity."""

    def __init__(
        self,
        eps_plasma: complex,
        L: float,
        z_phys: Tuple[float, float],
        z_plasma: Tuple[float, float] | None = None,
        z_smoothing: Tuple[float, float] | None = None,
        eps_out: complex = 1.0 + 0j,
        **kwargs,
    ) -> None:
        assert isinstance(eps_plasma, (int, float, complex))

        if z_plasma is None:
            z_plasma = z_phys
        if z_smoothing is None:
            z_smoothing = z_plasma

        assert z_phys[0] <= z_smoothing[0] <= z_plasma[0]
        assert z_plasma[0] < z_plasma[1] <= z_smoothing[1] <= z_phys[1]

        self.eps_plasma = complex(eps_plasma)
        self.eps_out = complex(eps_out)
        self.z_plasma = z_plasma
        self.z_smoothing = z_smoothing

        super().__init__(L=L, z_phys=z_phys, **kwargs)

    def estimate_eps_scale(self) -> float:
        return max(1.0, np.sqrt(np.abs(self.eps_plasma)), np.sqrt(np.abs(self.eps_out)))

    def boundary_regions(self):
        z0, _ = self.z_phys
        zs0, zs1 = self.z_smoothing
        _, z1 = self.z_phys
        return {"left": (z0, zs0), "right": (zs1, z1)}

    def decorate_field_plot(self, ax):  # pragma: no cover - plotting helper
        zs0, zs1 = self.z_smoothing
        zp0, zp1 = self.z_plasma
        ax.axvline(zs0, c="orange", ls="--", label="smoothing")
        ax.axvline(zs1, c="orange", ls="--")
        ax.axvline(zp0, c="red", ls="--", label=f"eps={self.eps_plasma}")
        ax.axvline(zp1, c="red", ls="--")
        ax.legend()

    def build_eps_profile(self, z: np.ndarray) -> np.ndarray:
        zs0, zs1 = self.z_smoothing
        zp0, zp1 = self.z_plasma
        eps = np.zeros(len(z), dtype=np_complex)
        eps_out = self.eps_out
        eps_plasma = self.eps_plasma

        mask = z <= zs0
        eps[mask] = eps_out

        mask = (z > zs0) & (z <= zp0)
        eps[mask] = eps_out + (eps_plasma - eps_out) * (z[mask] - zs0) / (zp0 - zs0)

        mask = (z > zp0) & (z < zp1)
        eps[mask] = eps_plasma

        mask = (z >= zp1) & (z < zs1)
        eps[mask] = eps_plasma + (eps_out - eps_plasma) * (z[mask] - zp1) / (zs1 - zp1)

        mask = z >= zs1
        eps[mask] = eps_out

        return eps.astype(np_complex)
