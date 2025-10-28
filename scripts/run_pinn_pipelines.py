"""Run PINN solvers for stored 1D plasma profile experiments.

This script mirrors the layout of the semi-analytical database by loading
Problem1D configurations from ``metadata.json`` files and executing PINN
pipelines defined in ``helpinn.torch.pipelines``. It stores trained model
artifacts, solution arrays, and diagnostic plots in a dedicated experiments
subdirectory so downstream analysis can reuse the results alongside the
semi-analytical catalogue.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from helpinn.physics.problems import (
    GaussianAbsorbingPlasmaProfile,
    PeriodicComplexPlasmaProfile,
    PiecewiseLinearPlasmaProfile,
    Problem1D,
    ReflectionlessPlasmaProfile,
)
from helpinn.torch.pipelines import HelmholtzDirectPINN, LieGeneratorsPINN

plt.style.use(["science", "no-latex"])


PROFILE_REGISTRY: Mapping[str, type[Problem1D]] = {
    "GaussianAbsorbingPlasmaProfile": GaussianAbsorbingPlasmaProfile,
    "PeriodicComplexPlasmaProfile": PeriodicComplexPlasmaProfile,
    "PiecewiseLinearPlasmaProfile": PiecewiseLinearPlasmaProfile,
    "ReflectionlessPlasmaProfile": ReflectionlessPlasmaProfile,
}

SOLVER_CHOICES = ("helmholtz", "lie")
DEFAULT_BOUNDARY_THICKNESSES: Sequence[float] = tuple((idx + 1) / 100 for idx in range(10))


@dataclass
class ExperimentContext:
    """Bundle paths used while processing a single experiment."""

    name: str
    input_dir: Path
    output_root: Path

    @property
    def output_dir(self) -> Path:
        return self.output_root / self.name


def deserialize_metadata(value: Any) -> Any:
    """Convert metadata JSON structures back to Python types."""
    if isinstance(value, dict):
        if set(value.keys()) == {"real", "imag"}:
            return complex(value["real"], value["imag"])
        return {key: deserialize_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [deserialize_metadata(item) for item in value]
    return value


def serialize_metadata(value: Any) -> Any:
    """Make solver outputs JSON serialisable."""
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return serialize_metadata(value.detach().cpu().numpy())
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, Mapping):
        return {key: serialize_metadata(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [serialize_metadata(item) for item in value]
    return value


def load_problem(profile_name: str, problem_params: Mapping[str, Any]) -> Problem1D:
    """Instantiate a Problem1D subclass from stored metadata."""
    if profile_name not in PROFILE_REGISTRY:
        raise KeyError(f"Unsupported profile '{profile_name}'.")

    problem_kwargs = deserialize_metadata(problem_params)
    profile_cls = PROFILE_REGISTRY[profile_name]
    return profile_cls(**problem_kwargs)


def load_truth_arrays(experiment_dir: Path) -> Dict[str, np.ndarray]:
    """Load reference arrays from ``solution.npz`` if available."""
    solution_path = experiment_dir / "solution.npz"
    if not solution_path.exists():
        return {}
    data = np.load(solution_path)
    return {key: data[key] for key in data.files}


def ensure_directory(path: Path, overwrite: bool) -> None:
    """Create ``path`` or clean it when overwrite is requested."""
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Directory '{path}' exists. Use --overwrite to replace its contents."
            )
        for item in path.iterdir():
            if item.is_dir():
                ensure_directory(item, overwrite=True)
            else:
                item.unlink()
    else:
        path.mkdir(parents=True, exist_ok=True)


def serialize_loss_history(loss_history: Mapping[str, MutableMapping[str, Sequence[float]]]) -> Dict[str, Dict[str, List[float]]]:
    """Convert loss history dictionaries into plain lists."""
    return {
        split: {key: list(values) for key, values in history.items()}
        for split, history in loss_history.items()
    }


def save_solution_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Persist solver outputs as an ``npz`` archive."""
    np.savez(path, **arrays)


def plot_field(
    z: np.ndarray,
    field_true: np.ndarray,
    field_pred: np.ndarray,
    title: str,
    path: Path,
) -> None:
    """Plot magnitude of fields and store the figure."""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(z, np.abs(field_true), label="|u_true|", linewidth=1.2)
    ax.plot(z, np.abs(field_pred), label="|u_pinn|", linestyle="--", linewidth=1.2)
    ax.set_xlabel("z")
    ax.set_ylabel("|u|")
    ax.set_title(title)
    ax.legend()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def compute_error_metrics(target: np.ndarray, prediction: np.ndarray) -> Dict[str, float]:
    """Compute simple error metrics between complex fields."""
    diff = prediction - target
    denom = np.linalg.norm(target.ravel())
    rel_l2 = float(np.linalg.norm(diff.ravel()) / denom) if denom else float("nan")
    max_abs = float(np.max(np.abs(diff)))
    return {"relative_l2": rel_l2, "max_abs_error": max_abs}


def run_lie_solver(
    context: ExperimentContext,
    problem: Problem1D,
    truth: Mapping[str, np.ndarray],
    device: str,
    overwrite: bool,
) -> None:
    """Execute the Lie Generators PINN and store its outputs."""
    output_dir = context.output_dir / "lie_generators"
    ensure_directory(output_dir, overwrite=overwrite)

    field_true = truth.get("field")
    if field_true is None:
        raise FileNotFoundError(
            f"Reference field not found for experiment '{context.name}'."
        )
    pinn = LieGeneratorsPINN(problem=problem, u_true=field_true, device=device)
    pinn.solve()
    field_pred = pinn.field().detach().cpu().numpy().reshape(-1)

    z = truth.get("z")
    if z is None:
        z = problem.z

    metrics = compute_error_metrics(field_true, field_pred)

    loss_history = serialize_loss_history(pinn.loss_history)
    best_model_path = output_dir / "model_state.pt"
    torch.save(pinn.best_model_state, best_model_path)

    solution_path = output_dir / "solution.npz"
    save_solution_npz(
        solution_path,
        {
            "z": np.asarray(z),
            "x": np.asarray(problem.x),
            "field_pred": field_pred,
            "field_true": field_true,
        },
    )

    figures_dir = context.output_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_filename = f"{context.name}_lie_generators_field.png"
    figure_path = figures_dir / figure_filename
    plot_field(
        np.asarray(z),
        field_true,
        field_pred,
        title=f"Lie Generators PINN",
        path=figure_path,
    )

    metadata_path = output_dir / "metadata.json"
    metadata = {
        "experiment": context.name,
        "solver": "LieGeneratorsPINN",
        "device": device,
        "metrics": metrics,
        "loss_history": loss_history,
        "artifacts": {
            "solution": solution_path.relative_to(context.output_root),
            "model_state": best_model_path.relative_to(context.output_root),
            "field_plot": figure_path.relative_to(context.output_root),
        },
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(serialize_metadata(metadata), handle, indent=2)


def run_helmholtz_solver(
    context: ExperimentContext,
    problem: Problem1D,
    truth: Mapping[str, np.ndarray],
    device: str,
    overwrite: bool,
    boundary_thicknesses: Sequence[float],
) -> None:
    """Execute Helmholtz PINN for a sweep of boundary thickness values."""
    field_true = truth.get("field")
    if field_true is None:
        raise FileNotFoundError(
            f"Reference field not found for experiment '{context.name}'."
        )
    z = truth.get("z")
    if z is None:
        z = problem.z

    solver_root = context.output_dir / "helmholtz_direct"
    solver_root.mkdir(parents=True, exist_ok=True)

    figures_dir = context.output_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    for thickness in boundary_thicknesses:
        run_dir = solver_root / f"boundary_{int(thickness * 100):03d}"
        ensure_directory(run_dir, overwrite=overwrite)

        pinn = HelmholtzDirectPINN(
            problem=problem,
            boundary_thickness=thickness,
            u_true=field_true,
            device=device,
        )
        pinn.solve()

        field_pred = pinn.field().detach().cpu().numpy().reshape(-1)
        metrics = compute_error_metrics(field_true, field_pred)
        loss_history = serialize_loss_history(pinn.loss_history)

        best_model_path = run_dir / "model_state.pt"
        torch.save(pinn.best_model_state, best_model_path)

        solution_path = run_dir / "solution.npz"
        save_solution_npz(
            solution_path,
            {
                "z": np.asarray(z),
                "x": np.asarray(problem.x),
                "field_pred": field_pred,
                "field_true": field_true,
                "boundary_thickness": np.asarray([thickness]),
            },
        )

        figure_filename = (
            f"{context.name}_helmholtz_boundary_{int(thickness * 100):03d}_field.png"
        )
        figure_path = figures_dir / figure_filename
        plot_field(
            np.asarray(z),
            field_true,
            field_pred,
            title=f"Helmholtz PINN (boundary={thickness:.2f})",
            path=figure_path,
        )

        metadata = {
            "experiment": context.name,
            "solver": "HelmholtzDirectPINN",
            "device": device,
            "boundary_thickness": thickness,
            "metrics": metrics,
            "loss_history": loss_history,
            "artifacts": {
                "solution": solution_path.relative_to(context.output_root),
                "model_state": best_model_path.relative_to(context.output_root),
                "field_plot": figure_path.relative_to(context.output_root),
            },
        }
        metadata_path = run_dir / "metadata.json"
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(serialize_metadata(metadata), handle, indent=2)


def process_experiments(
    input_dir: Path,
    output_dir: Path,
    solvers: Sequence[str],
    overwrite: bool,
    device: str,
    boundary_thicknesses: Sequence[float],
) -> None:
    """Coordinate solver execution for every stored experiment."""
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    for experiment_dir in sorted(input_dir.iterdir()):
        if not experiment_dir.is_dir():
            continue
        metadata_path = experiment_dir / "metadata.json"
        if not metadata_path.exists():
            continue

        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

        experiment_name = metadata.get("experiment") or experiment_dir.name
        context = ExperimentContext(
            name=experiment_name,
            input_dir=experiment_dir,
            output_root=output_dir,
        )
        context.output_dir.mkdir(parents=True, exist_ok=True)

        problem_params = metadata.get("problem_parameters", {})
        profile_name = metadata.get("profile_class")
        if profile_name is None:
            raise KeyError(f"'profile_class' missing in metadata for {experiment_name}.")

        problem = load_problem(profile_name, problem_params)

        truth_arrays = load_truth_arrays(experiment_dir)

        if "lie" in solvers:
            run_lie_solver(
                context=context,
                problem=problem,
                truth=truth_arrays,
                device=device,
                overwrite=overwrite,
            )

        if "helmholtz" in solvers:
            run_helmholtz_solver(
                context=context,
                problem=problem,
                truth=truth_arrays,
                device=device,
                overwrite=overwrite,
                boundary_thicknesses=boundary_thicknesses,
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PINN solvers on stored 1D plasma experiments."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("experiments") / "semi_analytical_database",
        help="Directory with semi-analytical experiment folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments") / "pinn_database",
        help="Directory where PINN solver artefacts will be stored.",
    )
    parser.add_argument(
        "--solvers",
        type=str,
        nargs="+",
        choices=SOLVER_CHOICES,
        default=list(SOLVER_CHOICES),
        help="Subset of solvers to run for each experiment.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device identifier (e.g., 'cpu', 'cuda', 'cuda:0').",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs in the target directory.",
    )
    parser.add_argument(
        "--boundary-thickness",
        type=float,
        nargs="+",
        help="Custom list of boundary thickness values for Helmholtz solver.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    boundary_thicknesses = (
        tuple(args.boundary_thickness)
        if args.boundary_thickness is not None
        else DEFAULT_BOUNDARY_THICKNESSES
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    process_experiments(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        solvers=tuple(args.solvers),
        overwrite=args.overwrite,
        device=args.device,
        boundary_thicknesses=boundary_thicknesses,
    )


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
