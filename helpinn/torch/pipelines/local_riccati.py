"""Domain-decomposed Riccati PINN with trainable complex output weights."""

from dataclasses import dataclass

from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

from helpinn.torch.training.spatial_weights import causal_weights


@dataclass(frozen=True)
class LocalNetwork:
    """A fixed tanh hidden layer with a hard incoming value at x=0."""

    length: float
    centers: np.ndarray
    transform: np.ndarray

    def features(self, x):
        slope = 2.0
        hidden = np.tanh(slope * (x[..., None] - self.centers))
        basis = hidden - np.tanh(-slope * self.centers)
        derivative = slope * (1 - hidden**2) / self.length
        return basis @ self.transform, derivative @ self.transform


def solve_local_riccati(case, z, *, width=10, cells_per_wavelength=4, audit=None,
                        causal_epsilon=None):
    """Minimize only the Riccati residual, enforcing continuity exactly.

    Sweep from the outgoing boundary toward the incident boundary. Each neural
    network inherits the previous network's endpoint as its initial value.
    Recover the complex field by quadrature of the learned Riccati ratio.
    """
    if (case.polarization != "s" or case.angle != 0
            or case.eps_in != case.eps_out or case.eps_in <= 0):
        raise ValueError("The local Riccati PINN requires normal TE incidence and equal exteriors.")
    z = np.asarray(z, dtype=float)
    if not np.all((0 <= z) & (z <= case.length)):
        raise ValueError("The evaluation grid must lie inside the computational domain.")
    vacuum_wavenumber = 2 * np.pi / case.wavelength
    carrier = vacuum_wavenumber * np.sqrt(case.eps_in)
    contrast_scale = vacuum_wavenumber**2 / (2 * carrier)
    centers = np.linspace(-0.15, 1.15, width)
    nodes = (leggauss(2 * width)[0] + 1) / 2
    quadrature_x, quadrature_w = leggauss(width)
    ratio = 0j
    log_forward = 0j
    field = np.empty(z.shape, dtype=np.complex128)
    optimization_s = reconstruction_s = collocation_gap = quadrature_gap = 0.0
    collocation_tail = 0.0
    min_weight = 1.0
    max_continuity_gap = 0.0
    for left, right, epsilon in reversed(case.segments()):
        edges = np.linspace(right, left, 1 + max(
            1, int(np.ceil((right - left) / case.wavelength * cells_per_wavelength))
        ))
        for start, end in zip(edges[:-1], edges[1:]):
            started = perf_counter()
            length = start - end
            if audit is not None:
                collocation_gap = max(collocation_gap, collocation_tail + length * nodes[0],
                                      length * np.max(np.diff(np.r_[0, nodes, 1])))
                collocation_tail = length * (1 - nodes[-1])
                audit.update(collocation_gap=collocation_gap, quadrature_gap=quadrature_gap)
            network = LocalNetwork(length, centers, np.eye(width))
            _, derivative = network.features(nodes)
            _, triangular = np.linalg.qr(derivative, mode="reduced")
            transform = solve_triangular(triangular, np.eye(width))
            network = LocalNetwork(length, centers, transform)
            basis, derivative = network.features(nodes)
            contrast = contrast_scale * (epsilon(start - length * nodes) - case.eps_in)

            def equation(parameters, jacobian=False):
                weights = parameters[:width] + 1j * parameters[width:]
                values = ratio + basis @ weights
                linear = 2j * carrier
                if jacobian:
                    jac = derivative - (linear + 2j * contrast * (1 + values))[:, None] * basis
                    return np.block([[jac.real, -jac.imag], [jac.imag, jac.real]])
                residual = derivative @ weights - linear * values - 1j * contrast * (1 + values)**2
                return np.r_[residual.real, residual.imag]

            parameters = np.zeros(2 * width)
            options = dict(method="lm", ftol=1e-12, xtol=1e-12, gtol=1e-12)
            if causal_epsilon is None:
                result = least_squares(equation, parameters,
                                       jac=lambda p: equation(p, jacobian=True), **options)
            else:
                groups = np.array_split(np.arange(len(nodes)), 4)
                for _ in range(4):
                    real, imag = np.split(equation(parameters), 2)
                    squares = (real**2 + imag**2) / carrier**2
                    losses = np.array([squares[group].mean() for group in groups])
                    weights = causal_weights(losses, causal_epsilon)
                    min_weight = min(min_weight, float(weights[-1]))
                    scales = np.repeat(np.sqrt(weights), [len(group) for group in groups])
                    scales = np.tile(scales, 2)
                    result = least_squares(
                        lambda p: scales * equation(p), parameters,
                        jac=lambda p: scales[:, None] * equation(p, jacobian=True),
                        max_nfev=15, **options,
                    )
                    parameters = result.x
            if not result.success and not (causal_epsilon is not None and result.status == 0):
                raise RuntimeError(f"Local Riccati optimization failed at z={start}: {result.message}")
            optimization_s += perf_counter() - started
            started = perf_counter()
            weights = result.x[:width] + 1j * result.x[width:]
            mask = (z >= end) & (z <= start)
            coordinates = np.r_[(start - z[mask]) / length, 1.0]
            values = ratio + network.features(coordinates)[0] @ weights
            points = coordinates[:, None] * (1 + quadrature_x) / 2
            if audit is not None:
                quadrature_gap = max(quadrature_gap, length * np.max(
                    np.diff(np.r_[0, points[-1], 1])))
                audit["quadrature_gap"] = quadrature_gap
            values_at_points = ratio + network.features(points)[0] @ weights
            contrast_at_points = contrast_scale * (epsilon(start - length * points) - case.eps_in)
            log_amplitudes = log_forward - 1j * length * coordinates / 2 * (
                (carrier + contrast_at_points * (1 + values_at_points)) @ quadrature_w
            )
            field[mask] = np.exp(log_amplitudes[:-1]) * (1 + values[:-1])
            if audit is not None and causal_epsilon is not None:
                incoming = ratio + (network.features(np.array([0.0]))[0] @ weights)[0]
                max_continuity_gap = max(max_continuity_gap, abs(incoming - ratio))
            ratio = values[-1]
            log_forward = log_amplitudes[-1]
            reconstruction_s += perf_counter() - started
    started = perf_counter()
    field = field * np.exp(-log_forward)
    amplitudes = np.array([ratio, np.exp(-log_forward)])
    if audit is not None:
        audit.update(optimization_s=optimization_s,
                     reconstruction_s=reconstruction_s + perf_counter() - started)
    if audit is not None and causal_epsilon is not None:
        audit.update(min_weight=min_weight, continuity_gap=max_continuity_gap)
    return field, amplitudes
