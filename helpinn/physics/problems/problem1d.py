from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, Iterable, Tuple

import numpy as np
import matplotlib.pyplot as plt

import torch

import scienceplots  # type: ignore
plt.style.use(["science", "no-latex"])

from helpinn.utils.dtypes import np_complex, np_float


class Problem1D(ABC):
    """Abstract base class for 1D plasma (or Helmholtz-like) problems."""

    def __init__(
        self,
        L: float,
        z_phys: Tuple[float, float],
        wave_type: str = "s",
        theta: float = 0.0,
        densify: float = 1.0,
        strat: str = "linear",
        amount_pts: int | None = None,
    ) -> None:
        if L == 0:
            raise ValueError("Wavelength L must be non-zero.")
        if densify < 1.0:
            raise ValueError("densify must be >= 1.")

        self.L = L
        self.z_phys = z_phys
        self.wave_type = wave_type
        self.theta = theta
        self.densify = densify
        self.strat = strat

        self.k_L = 2 * np.pi / L
        self.sim_size = z_phys[1] - z_phys[0]

        if amount_pts is None:
            amount_pts = self._estimate_default_points()
        if amount_pts <= 1:
            raise ValueError("amount_pts must be > 1.")

        self.amount_pts = amount_pts
        self.dz = self.sim_size / amount_pts

        self.z = self.sample_z(z_phys[0], z_phys[1], amount_pts, strat)
        self.eps = self.build_eps_profile(self.z)
        if self.eps.shape != self.z.shape:
            raise ValueError("build_eps_profile must return an array matching z-grid size.")
        self.eps = self.eps.astype(np_complex)

        self.k2 = self.eps * self.k_L**2
        self.x, self.k2_angle = self.adjust_polarization_angle()

    # ---- Required overrides -------------------------------------------------

    @abstractmethod
    def estimate_eps_scale(self) -> float:
        """Return a scale parameter capturing the magnitude of epsilon."""

    @abstractmethod
    def build_eps_profile(self, z: np.ndarray) -> np.ndarray:
        """Construct complex permittivity profile on grid z."""

    # ---- Sampling utilities -------------------------------------------------

    def _estimate_default_points(self) -> int:
        scale = max(1.0, float(self.estimate_eps_scale()))
        pts = math.ceil(np.abs(self.k_L) * scale * self.sim_size * self.densify)
        return max(2, pts)

    def sample_z(self, z0: float, z1: float, amount_pts: int, strat: str) -> np.ndarray:
        if strat == "linear":
            return np.linspace(z0, z1, amount_pts, dtype=np_float)
        if strat == "uniform":
            z = np.random.uniform(z0, z1, amount_pts).astype(np_float)
            return np.sort(z)
        raise ValueError("Sampling strategy not supported. Expected 'linear' or 'uniform'.")

    # ---- Boundary-condition helpers ----------------------------------------

    def boundary_regions(self) -> Dict[str, Tuple[float, float]]:
        """Return integration windows for 'left'/'right' boundary sampling."""
        z0, z1 = self.z_phys
        pad = 0.05 * (z1 - z0)
        return {"left": (z0, z0 + pad), "right": (z1 - pad, z1)}

    def sample_BC(self, strat: str, side: str) -> Tuple[np.ndarray, np.ndarray]:
        regions = self.boundary_regions()
        if side not in regions:
            raise ValueError(f"Unknown side '{side}'. Available sides: {list(regions)}")

        z0, z1 = regions[side]
        mask = (self.z > z0) * (self.z <= z1)
        x = self.x[mask]
        k = np.sqrt(self.k2_angle)[mask]
        return x, k

    # ---- Wave polarisation handling ----------------------------------------

    def adjust_polarization_angle(self) -> Tuple[np.ndarray, np.ndarray]:
        kappa2 = self.k_L**2 * np.sin(self.theta) ** 2
        k2_angle = (self.k2 - kappa2).astype(np_complex)

        if self.wave_type == "s":
            x = self.z
        elif self.wave_type == "p":
            x_vals = [self.z[0].item()]
            for i in range(len(self.z) - 1):
                x_vals.append(x_vals[i] + self.eps[i] * (self.z[i + 1] - self.z[i]))
            x = np.array(x_vals, dtype=np_float)
        else:
            raise ValueError("wave_type must be 's' or 'p'.")
        return x, k2_angle

    # ---- Plotting utilities -------------------------------------------------

    def _to_numpy(self, arr) -> np.ndarray:
        if torch is not None and isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy()
        if isinstance(arr, np.ndarray):
            return arr
        return np.asarray(arr)

    def plot_field(  # pragma: no cover - plotting convenience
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
        self.decorate_field_plot(ax)
        fig.tight_layout()
        if show:
            plt.show()
        else:
            return ax

    def plot_k(  # pragma: no cover - plotting convenience
        self,
        field: Tuple[Iterable, Iterable] | None = None,
        field_mode: str = "abs",
        ax: plt.Axes | None = None,
        show: bool = True,
    ) -> plt.Axes:
        """Visualise real/imaginary part of squared local wavenumber with optional field."""
        z = self.z
        k2 = self.k2_angle
        k2_real = k2.real
        k2_imag = k2.imag

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 3))
        else:
            fig = ax.figure

        ax.axhline(0.0, color="black", lw=0.6, alpha=0.6)
        transparency = 0.25 if field is None else 0.10
        line_alpha = 1.0 if field is None else 0.6
        ax.fill_between(
            z, 0, k2_real, color="tab:blue", alpha=transparency, label=r"$\Re\{k^2(z)\}$"
        )
        ax.fill_between(
            z, 0, k2_imag, color="tab:red", alpha=transparency, label=r"$\Im\{k^2(z)\}$"
        )
        ax.plot(z, k2_real, color="tab:blue", lw=1.0, alpha=line_alpha)
        ax.plot(z, k2_imag, color="tab:red", lw=1.0, alpha=line_alpha)
        ax.set_ylabel(r"$k^2(z)$")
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

        ax.set_title("Squared local wavenumber profile")
        fig.tight_layout()
        if show:
            plt.show()
        else:
            return ax

    def decorate_field_plot(self, ax: plt.Axes) -> None:  # pragma: no cover - hook
        """Hook for subclasses to add geometry annotations."""
        return
