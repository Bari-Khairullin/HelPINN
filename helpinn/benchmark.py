"""One-dimensional grant cases, the PlasmaTorch adapter, and PINN benchmarks."""

from dataclasses import dataclass
from time import perf_counter
import warnings

import numpy as np
import torch
from torch import nn

from helpinn.torch.dataset import Dataset
from helpinn.torch.equations import DataEqn, Lp, derivative
from helpinn.torch.models import FNN, FourierFeatures, ViewComplex
from helpinn.torch.pipelines import HelmholtzDirectPINN, LieGeneratorsPINN
from helpinn.torch.training import Trainer


@dataclass(frozen=True)
class Case:
    name: str
    profile: str
    regime: str
    thickness: float
    density: float
    collision: float
    eps_in: float = 1.0
    eps_out: float = 1.0
    angle: float = 0.0
    polarization: str = "s"
    wavelength: float = 1.0
    left: float = 0.5
    right: float = 0.5

    @property
    def length(self):
        return self.left + self.thickness + self.right

    def segments(self):
        peak = self.density / (1 + 1j * self.collision)
        left = self.left
        middle = left + self.thickness / 2
        right = left + self.thickness
        if self.profile == "step":
            plasma = [(left, middle, lambda x: 1 - 0.45 * peak + 0 * x),
                      (middle, right, lambda x: 1 - peak + 0 * x)]
        else:
            def epsilon(x):
                fraction = (x - left) / self.thickness
                if self.profile == "slab":
                    return 1 - peak + 0 * x
                if self.profile == "linear":
                    return 1 - peak * fraction
                if self.profile == "exponential":
                    return 1 - peak * np.expm1(3 * fraction) / np.expm1(3)
                raise ValueError(f"Unknown profile {self.profile}")

            plasma = [(left, right, epsilon)]

        return [
            (0, left, lambda x: self.eps_in + 0j * x),
            *plasma,
            (right, self.length, lambda x: self.eps_out + 0j * x),
        ]

    def epsilon(self, x):
        out = np.empty(x.shape, dtype=np.complex128)
        for start, end, function in self.segments():
            mask = (x >= start) & (x <= end)
            out[mask] = function(x[mask])
        return out

    def reference_nodes(self, points_per_wavelength):
        grids, values = [], []
        for start, end, epsilon in self.segments():
            count = max(1, int(np.ceil((end - start) / self.wavelength * points_per_wavelength)))
            z = np.linspace(start, end, count + 1)
            grids.append(z)
            values.append(epsilon(z))
        z, eps = np.concatenate(grids), np.concatenate(values)
        indices = np.r_[0, np.arange(z.size), z.size - 1]
        return z[indices], eps[indices]

    def powers(self, reflection, transmission):
        xi = (self.eps_in, self.eps_out) if self.polarization == "p" else (1, 1)
        k = np.sqrt(np.array([self.eps_in, self.eps_out], dtype=complex)
                    - self.eps_in * np.sin(self.angle)**2)
        incoming, outgoing = (k / xi).real
        reflected = float(abs(reflection)**2)
        transmitted = float(outgoing / incoming * abs(transmission)**2)
        return np.array([reflected, transmitted, 1 - reflected - transmitted])


def tm_case():
    return Case("tm-critical-angle", "slab", "critical-angle", 100, 0, 0,
                1.33**2, 1.0, 1.01 * np.arcsin(1 / 1.33), "p", 10, 50, 50)


def plasma_reference(case, z, resolution, *, exact_zero_te=False):
    """Return incident-normalized complex u on z and boundary-plane amplitudes."""
    from plast import Plasma, Pulse, Solver

    grid, eps = case.reference_nodes(resolution)
    plasma = Plasma(grid=torch.from_numpy(grid), permittivity=torch.from_numpy(eps))
    pulse = Pulse(
        fft=torch.ones(1, dtype=torch.complex128),
        fftfreq=torch.tensor([1 / case.wavelength], dtype=torch.float64),
        angle_incidence=torch.tensor([case.angle], dtype=torch.float64),
        polarization=case.polarization,
    )
    with torch.no_grad(), warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        solver = Solver(plasma, pulse)
        if exact_zero_te:
            if case.polarization != "s" or case.angle != 0:
                raise ValueError("The zero-permittivity continuation requires normal TE.")
            zero = solver.wavenumber_longitudinal == 0
            # At k=0 the physical-basis step is exact (constant derivative).
            # A duplicate interface node has dx=0 and preserves both components.
            solver.adiabatic_mask[:, 1:] &= ~(zero[:, :-1] | zero[:, 1:])
        result = solver.solve(track_all_nodes=True)
    field = np.interp(z, grid, result.u_nodes[0].numpy())
    r, t = result.R.item(), result.T.item()
    return field, np.array([r, t]), sorted({str(item.message) for item in messages})


def relative_l2(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def checked_reference(case, z, points_per_wavelength, tolerance):
    start = perf_counter()
    coarse, amplitudes, coarse_warnings = plasma_reference(case, z, points_per_wavelength)
    for multiplier in (2, 4, 8):
        fine, fine_amplitudes, fine_warnings = plasma_reference(case, z, multiplier * points_per_wavelength)
        powers = case.powers(*fine_amplitudes)
        grid_error = relative_l2(coarse, fine)
        power_error = np.max(np.abs(case.powers(*amplitudes) - powers))
        if (grid_error <= tolerance and power_error <= tolerance
                and np.isfinite(fine).all() and np.isfinite(powers).all()
                and np.min(powers) >= -tolerance):
            return fine, powers, fine_amplitudes, {
                "reference_s": perf_counter() - start,
                "reference_grid_error": grid_error,
                "reference_power_grid_error": float(power_error),
                "reference_resolution": multiplier * points_per_wavelength,
                "warnings": sorted(set(coarse_warnings + fine_warnings)),
            }
        coarse, amplitudes, coarse_warnings = fine, fine_amplitudes, fine_warnings
    raise FloatingPointError(f"Reference failed grid convergence or passivity: {grid_error=}, {power_error=}")


class TEProblem:
    """The subset of Problem1D consumed by the two PINN pipelines."""

    wave_type = "s"

    def __init__(self, case, count):
        # Keep collocation off the material jumps and retain the two boundary planes.
        edges = np.linspace(0, case.length, count + 1)
        nodes = np.r_[0, (edges[:-1] + edges[1:]) / 2, case.length]
        self.x = nodes.astype(np.float32)
        self.carrier = 2 * np.pi / case.wavelength
        self.k2_angle = (self.carrier**2 * case.epsilon(self.x)).astype(np.complex64)
        self.k_angle = np.sqrt(self.k2_angle)

    def sample_BC(self, side, thick):
        index = 0 if side == "left" else -1
        return np.array([self.x[index]]), np.array([self.k_angle[index]])


def build_model(carrier, config, variant):
    features = FourierFeatures(1, 4, carrier, carrier / 4)
    depth = config["depth"] + 2 * (variant == "depth")
    activation = nn.SiLU if variant == "activation" else nn.Tanh
    network = FNN(features.out_dim, 2, [config["width"]] * depth,
                  [activation() for _ in range(depth)])
    if variant == "initialization":
        for layer in network.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    return nn.Sequential(features, network, ViewComplex())


class AdaptiveWeights:
    """Weight terms by their relative lack of improvement over the last five steps."""

    def get_component_weights(self, *histories, verbose=False):
        progress = torch.stack([torch.log((h[-1] + 1e-12) / (h[0] + 1e-12)) for h in histories])
        return (len(histories) * torch.softmax(progress.clamp(-2, 2), 0)).tolist()


def train(case, z, config, method, variant, seed, device, target=None, *,
          causal_epsilon=None, audit=None, model_factory=build_model):
    torch.manual_seed(seed)
    model = model_factory(2 * np.pi / case.wavelength, config, variant).to(device)
    if method == "fit":
        x = torch.as_tensor(z, dtype=torch.float32, device=device)[:, None]
        u = torch.as_tensor(target, dtype=torch.complex64, device=device)[:, None]
        pipeline = Trainer(model)
        equations = Dataset([DataEqn("data", Lp(), 1, x, u)])
    else:
        if case.polarization != "s" or case.angle != 0:
            raise ValueError("The benchmark PINNs are configured for normal incidence.")
        problem = TEProblem(case, config["collocation"])
        pipeline_type = HelmholtzDirectPINN if method == "direct" else LieGeneratorsPINN
        pipeline = pipeline_type(problem, model=model, device=device)
        equations = pipeline.train_ds
        if method == "direct":
            equations["PDE"].weight = 1 / problem.carrier**4
            equations["TBC_inc"].weight = 10 / problem.carrier**2
            equations["TBC_out"].weight = 10 / problem.carrier**2
        else:
            equations["PDE"].weight = 1 / problem.carrier**2
    before_step = None
    if causal_epsilon is not None:
        from helpinn.torch.training.spatial_weights import SpatialResidualNorm

        if method not in ("direct", "lie") or variant != "baseline":
            raise ValueError("Spatial weights require a baseline direct or global Riccati PINN.")
        pde = equations["PDE"]
        coords = pde.x if method == "direct" else pde.y
        norm = SpatialResidualNorm(coords.detach().flatten(), scale=pde.weight,
                                   epsilon=causal_epsilon)
        pde.norm = norm

        def before_step(optimizer):
            if isinstance(optimizer, torch.optim.LBFGS):
                norm.freeze(pde.get_pointwise_residual(model))

    initial_weights = [eq.weight for eq in equations]

    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)

    sync()
    start = perf_counter()
    adam = torch.optim.Adam(model.parameters(), lr=0.005)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=5,
                              line_search_fn="strong_wolfe")
    adaptive = AdaptiveWeights() if variant == "adaptive" else None
    pipeline.fit(
        [(adam, config["adam_steps"]), (lbfgs, config["lbfgs_steps"])],
        equations, softadapt_object=adaptive, progress=False, base_weights=initial_weights,
        before_step=before_step,
    )
    sync()
    training_s = perf_counter() - start
    if causal_epsilon is not None and audit is not None:
        audit["min_weight"] = norm.min_weight

    start = perf_counter()
    if method == "lie":
        field, r, t = pipeline.scattering(z, problem.carrier**2 * case.epsilon(z))
        amplitudes = np.array([r.item(), t.item()])
    else:
        with torch.no_grad():
            field = model(torch.as_tensor(z, dtype=torch.float32, device=device)[:, None])
        amplitudes = None
        if method == "direct":
            boundary = torch.tensor([0.0, case.length], device=device,
                                    requires_grad=True)[:, None]
            boundary_field = model(boundary)
            slope = derivative(boundary_field, boundary, 0)
            r = (boundary_field[0] - slope[0] / (1j * problem.carrier)) / 2
            t = (boundary_field[1] + slope[1] / (1j * problem.carrier)) / 2
            amplitudes = np.array([r.item(), t.item()])
    sync()
    prediction_s = perf_counter() - start
    field = field.detach().cpu().numpy().ravel()
    if not np.isfinite(field).all() or (amplitudes is not None and not np.isfinite(amplitudes).all()):
        raise FloatingPointError("Non-finite predicted field or amplitudes")
    return field, amplitudes, training_s, prediction_s
