from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Iterable, Tuple
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt

import torch

import scienceplots  # type: ignore
plt.style.use(["science", "no-latex"])

from helpinn.utils.dtypes import np_complex, np_float

@dataclass
class Problem1D(ABC):
    """Abstract base class for 1D plasma (or Helmholtz-like) problems."""

    L: float
    z_phys: Tuple[float, float]
    z_plasma: Tuple[float, float] = None
    z_smoothing: Tuple[float, float] = None
    eps_plasma: complex = 1.0 + 0j
    eps_in: complex = 1.0 + 0j
    eps_out: complex = 1.0 + 0j
    wave_type: str = "s"
    theta: float = 0.0
    densify: float = 10.0
    strat: str = "linear"
    amount_pts: int = None
    step_size: float = None
    def __post_init__(self) -> None:

        # unpack parameters
        L = self.L
        z_phys = self.z_phys
        z_plasma = self.z_plasma
        z_smoothing = self.z_smoothing
        amount_pts = self.amount_pts
        step_size = self.step_size

        # post init
        if z_plasma is None:
            z_plasma = z_phys
        if z_smoothing is None:
            z_smoothing = z_plasma
        self.z_plasma = z_plasma
        self.z_smoothing = z_smoothing

        self.k_L = 2 * np.pi / L
        self.sim_size = z_phys[1] - z_phys[0]

        if amount_pts is None:
            self.amount_pts = self._estimate_default_points()

        self.z = self._sample_z()
        self.eps = self._build_eps_profile()
        self.eps = self._linear_smoothing().astype(np_complex)

        self.k2 = self.eps * self.k_L**2
        self.k = np.sqrt(self.k2).astype(np_complex)
        self.x, self.k2_angle = self._adjust_polarization_angle()
        self.k_angle = np.sqrt(self.k2_angle).astype(np_complex)
        self.dx, self.dk_angle, self.dk2_angle = self._compute_derivatives()
        pass

    @abstractmethod
    def _build_eps_profile(self) -> np.ndarray:
        """Construct complex permittivity profile on grid z."""

    # ---- Sampling utilities -------------------------------------------------

    def _estimate_default_points(self) -> int:
        if self.step_size is not None:
            pts = math.ceil(self.sim_size / self.step_size)
            return max(2, pts)
        scale = max(
            1.0, 
            np.sqrt(np.abs(self.eps_plasma)), 
            np.sqrt(np.abs(self.eps_out)),
            np.sqrt(np.abs(self.eps_in)),
        )
        pts = math.ceil(np.abs(self.k_L) * scale * self.sim_size * self.densify)
        return max(2, pts)

    def _sample_z(self) -> np.ndarray:
        z0 = self.z_phys[0]
        z1 = self.z_phys[1]
        amount_pts = self.amount_pts
        if self.strat == "linear":
            return np.linspace(z0, z1, amount_pts, dtype=np_float)
        if self.strat == "uniform":
            z = np.random.uniform(z0, z1, amount_pts).astype(np_float)
            return np.sort(z)
        raise ValueError("Sampling strategy not supported. Expected 'linear' or 'uniform'.")

    # ---- Boundary-condition helpers ----------------------------------------

    def sample_BC(self, side: str, thick: None) -> Tuple[np.ndarray, np.ndarray]:
        p1 = self.z_phys[0]
        p4 = self.z_phys[1]
        p2 = self.z_smoothing[0] if thick is None else (p1+thick)
        p3 = self.z_smoothing[1] if thick is None else (p4-thick)
        regions = {
            "left": (p1, p2),
            "right": (p3, p4)
        }
        if side not in regions:
            raise ValueError(f"Unknown side '{side}'. Available sides: {list(regions)}")

        z0, z1 = regions[side]
        mask = (self.z > z0) * (self.z <= z1)
        if mask.any():
            x = self.x[mask]
            k_angle = np.sqrt(self.k2_angle[mask]).astype(np_complex)
        else:
            if side == 'left':
                x = self.x[:1]
                k_angle = np.sqrt(self.k2_angle[:1]).astype(np_complex)
            else:
                x = self.x[-1:]
                k_angle = np.sqrt(self.k2_angle[-1:]).astype(np_complex)
        return x, k_angle

    # ---- Wave polarisation handling ----------------------------------------

    def _adjust_polarization_angle(self) -> Tuple[np.ndarray, np.ndarray]:
        kappa2 = self.k_L**2 * np.sin(self.theta) ** 2 * self.eps_in
        k2_angle = (self.k2 - kappa2).astype(np_complex)

        if self.wave_type == "s":
            x = self.z
        elif self.wave_type == "p":
            dz = np.zeros_like(self.z)
            dz[:-1] = np.diff(self.z)
            dz[-1] = dz[-2]
            increments = self.eps * dz
            cumulative = np.zeros_like(self.z, dtype=np_complex)
            cumulative[1:] = np.cumsum(0.5 * (increments[:-1]+increments[1:]))
            start = self.z[0]
            x = (start + cumulative).astype(np_complex)
        else:
            raise ValueError("wave_type must be 's' or 'p'.")
        return x, k2_angle

    def _compute_derivatives(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute centered finite-difference derivatives of k and k^2."""
        x = self.x
        k2 = self.k2_angle
        k = self.k_angle

        dx = np.diff(x, prepend=x[0], append=x[-1])
        dx[0] = x[1] - x[0]
        dx[-1] = x[-1] - x[-2]


        dk = np.zeros_like(k2, dtype=np_complex)
        dk2 = np.zeros_like(k2, dtype=np_complex)

        dx_forward = x[2:] - x[:-2]
        dk[1:-1] = (k[2:] - k[:-2]) / dx_forward
        dk2[1:-1] = (k2[2:] - k2[:-2]) / dx_forward

        dx_left = x[1] - x[0]
        dk[0] = (k[1] - k[0]) / dx_left
        dk2[0] = (k2[1] - k2[0]) / dx_left

        dx_right = x[-1] - x[-2]
        dk[-1] = (k[-1] - k[-2]) / dx_right
        dk2[-1] = (k2[-1] - k2[-2]) / dx_right

        return dx, dk, dk2

    # ---- Plotting utilities -------------------------------------------------

    def _to_numpy(self, arr) -> np.ndarray:
        if torch is not None and isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy()
        if isinstance(arr, np.ndarray):
            return arr
        return np.asarray(arr)

    def plot_field(
        self,
        z,
        field,
        reimag: bool = False,
        abs: bool = True,
        ax: plt.Axes | None = None,
        show: bool = True,
    ) -> plt.Axes:
        z = self._to_numpy(z)
        field = self._to_numpy(field)

        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(figsize=(10, 3))
        else:
            fig = ax.figure

        if abs:
            ax.plot(
                z,
                np.abs(field),
                label=r"$|u(z)|, \lambda_{plasma}=$" + f"{self.L}" + r"$\mu$",
                lw=0.8,
                c="green",
            )
        if reimag:
            ax.plot(z, field.real, label=r"$\Re\{u(z)\}$", lw=0.8, c="blue")
            ax.plot(z, field.imag, label=r"$\Im\{u(z)\}$", lw=0.8, c="red")

        ax.set_xlabel(r"$z, \mu$")
        ax.legend()
        self._decorate_field_plot(ax)
        fig.tight_layout()
        if show:
            plt.show()
        else:
            return ax

    # ---- Smoothing utilities -----------------------------------------------

    @staticmethod
    def _validate_regions(self) -> None:
        z0, z1 = self.z_phys
        zp0, zp1 = self.z_plasma
        zs0, zs1 = self.z_smoothing
        if not (z0 <= zs0 <= zp0):
            raise ValueError("Expected z_phys[0] <= z_smoothing[0] <= z_plasma[0].")
        if not (zp0 < zp1 <= zs1 <= z1):
            raise ValueError("Expected z_plasma[0] < z_plasma[1] <= z_smoothing[1] <= z_phys[1].")
        pass

    def _linear_smoothing(self) -> np.ndarray:
        """Piecewise-linear window equal to one inside the plasma region."""
        z = self.z
        zs0, zs1 = self.z_smoothing
        zp0, zp1 = self.z_plasma
        eps_in = self.eps_in
        eps_out = self.eps_out
        eps = self.eps

        smoothed_eps = np.zeros_like(z, dtype=np_complex)

        mask = z <= zs0
        smoothed_eps[mask] += eps_in

        if zs0 != zp0:
            mask = (z > zs0) & (z <= zp0)
            eps_high = eps[mask][-1]
            smoothed_eps[mask] += eps_in + (z[mask] - zs0) * (eps_high - eps_in) / (zp0 - zs0)

        mask = (z > zp0) & (z < zp1)
        smoothed_eps[mask] += eps[mask]

        if zp1 != zs1:
            mask = (z >= zp1) & (z < zs1)
            eps_high = eps[mask][0]
            smoothed_eps[mask] += eps_high + (z[mask] - zp1) * (eps_out - eps_high) / (zs1 - zp1)

        mask = z >= zs1
        smoothed_eps[mask] += eps_out

        return smoothed_eps

    def plot_k(  # pragma: no cover - plotting convenience
        self,
        field: Tuple[Iterable, Iterable] | None = None,
        field_mode: str = "abs",
        ax: plt.Axes | None = None,
        show: bool = True,
    ) -> plt.Axes:
        """Visualise the complex permittivity with optional field overlay."""
        z = self.z
        eps = self.eps
        eps_real = np.real(eps)
        eps_imag = np.imag(eps)

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 3))
        else:
            fig = ax.figure

        ax.axhline(0.0, color="black", lw=0.6, alpha=0.6)
        transparency = 0.25 if field is None else 0.10
        line_alpha = 1.0 if field is None else 0.6
        ax.fill_between(
            z,
            0,
            eps_real,
            color="tab:blue",
            alpha=transparency,
            label=r"$\Re\{\varepsilon(z)\}$",
        )
        ax.fill_between(
            z,
            0,
            eps_imag,
            color="tab:red",
            alpha=transparency,
            label=r"$\Im\{\varepsilon(z)\}$",
        )
        ax.plot(z, eps_real, color="tab:blue", lw=1.0, alpha=line_alpha)
        ax.plot(z, eps_imag, color="tab:red", lw=1.0, alpha=line_alpha)
        ax.set_ylabel(r"$\varepsilon(z)$")
        ax.set_xlabel("z")

        if field is not None:
            field_z, field_u = field
            field_z = self._to_numpy(field_z)
            field_u = self._to_numpy(field_u)
            ax2 = ax.twinx()
            if field_mode == "abs":
                values = np.abs(field_u)
                label = r"$|u(z)|$"
            elif field_mode == "real":
                values = np.real(field_u)
                label = r"$\Re\{u(z)\}$"
            elif field_mode == "imag":
                values = np.imag(field_u)
                label = r"$\Im\{u(z)\}$"
            else:
                raise ValueError("field_mode must be one of {'abs','real','imag'}.")
            ax2.plot(field_z, values, color="tab:green", lw=1.0, label=label)
            ax2.set_ylabel(label)
            lines, labels = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            legend = ax.legend(
                lines + lines2,
                labels + labels2,
                loc="upper left",
                bbox_to_anchor=(1.08, 1.0),
                borderaxespad=0.0,
                framealpha=0.95,
            )
        else:
            legend = ax.legend(
                loc="upper left",
                bbox_to_anchor=(1.08, 1.0),
                borderaxespad=0.0,
                framealpha=0.95,
            )
        legend.get_frame().set_facecolor("white")
        
        waveinv = math.ceil(1 / self.L)
        ax.set_title(f"Permittivity profile (wavelength=1/{waveinv})")
        fig.tight_layout()
        if show:
            plt.show()
        else:
            return ax

    def _decorate_field_plot(self, ax: plt.Axes) -> None:  # pragma: no cover - hook
        """Hook for subclasses to add geometry annotations."""
        return
