"""Run PINN solvers on the semi-analytical database."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from helpinn.physics.problems import Problem1D
from helpinn.torch.pipelines import HelmholtzDirectPINN, LieGeneratorsPINN

SOLVER_CHOICES = ("helmholtz", "lie")
DEFAULT_BOUNDARY_THICKNESSES: Sequence[float] = tuple((idx + 1) / 100 for idx in range(1,10,2))
PROBLEM_FILENAME = "problem.pkl"
FIELD_FILENAME = "field.npy"


@dataclass(frozen=True)
class Experiment:
    """Container for a semi-analytical experiment."""

    name: str
    directory: Path
    metadata: Dict[str, Any]
    problem: Problem1D
    field_true: np.ndarray

    @property
    def description(self) -> str:
        return self.metadata.get("description", "")

    @property
    def wavelength(self) -> float:
        return float(self.problem.L)


def serialize_metadata(value: Any) -> Any:
    """Convert Python objects into JSON-serialisable values."""
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: serialize_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize_metadata(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def load_experiment(directory: Path) -> Experiment:
    """Load metadata, problem, and analytical field from disk."""
    metadata_path = directory / "metadata.json"
    metadata: Dict[str, Any] = {}
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

    problem_path = directory / PROBLEM_FILENAME
    if not problem_path.exists():
        raise FileNotFoundError(f"Missing '{PROBLEM_FILENAME}' in {directory}.")
    with problem_path.open("rb") as handle:
        problem = pickle.load(handle)

    field_path = directory / FIELD_FILENAME
    if not field_path.exists():
        raise FileNotFoundError(f"Missing '{FIELD_FILENAME}' in {directory}.")
    field_true = np.load(field_path).reshape(-1)

    name = metadata.get("experiment", directory.name)
    return Experiment(
        name=name,
        directory=directory,
        metadata=metadata,
        problem=problem,
        field_true=field_true,
    )


def iter_experiments(root: Path) -> Iterable[Experiment]:
    """Yield every experiment stored under ``root``."""
    for item in sorted(root.iterdir()):
        if not item.is_dir():
            continue
        try:
            yield load_experiment(item)
        except FileNotFoundError as exc:
            print(f"Skipping {item}: {exc}")


def clone_problem(problem: Problem1D) -> Problem1D:
    """Deep copy a Problem1D instance using pickle for solver isolation."""
    return pickle.loads(pickle.dumps(problem))


def compute_rmse(reference: np.ndarray, candidate: np.ndarray) -> float:
    diff = candidate - reference
    return float(np.sqrt(np.mean(np.abs(diff) ** 2)))


def tensor_to_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().reshape(-1)


def convert_loss_history(history: Dict[str, Dict[str, Sequence[float]]]) -> Dict[str, Dict[str, Sequence[float]]]:
    result: Dict[str, Dict[str, Sequence[float]]] = {}
    for split, records in history.items():
        result[split] = {name: list(values) for name, values in records.items()}
    return result


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def estimate_flops(param_count: int, iterations: int, derivative_order: int) -> int:
    """Crude FLOPs estimate based on parameter count, training steps, and PDE order."""
    multiplier = derivative_order + 1
    return param_count * iterations * multiplier


def prepare_directory(path: Path, overwrite: bool, *, description: str) -> None:
    """Create ``path``; remove it first when overwrite is requested."""
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f"{description} '{path}' exists. Re-run with --overwrite to replace it."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def save_permittivity_plot(
    problem: Problem1D,
    z: np.ndarray,
    field_true: np.ndarray,
    field_pred: np.ndarray,
    path: Path,
    title_suffix: str,
) -> Path:
    z = np.asarray(z)
    field_true = np.asarray(field_true)
    field_pred = np.asarray(field_pred)

    ax = problem.plot_k(show=False)
    fig = ax.figure
    field_ax = ax.twinx()
    field_ax.plot(
        z,
        np.abs(field_pred),
        color="tab:green",
        linewidth=1.0,
        label=r"$|u_{\mathrm{PINN}}(z)|$",
    )
    field_ax.plot(
        z,
        np.abs(field_true),
        linestyle="--",
        color="tab:orange",
        linewidth=1.0,
        label=r"$|u_{\mathrm{true}}(z)|$",
    )
    field_ax.set_ylabel(r"$|u(z)|$")

    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = field_ax.get_legend_handles_labels()
    ax.legend(
        lines + lines2,
        labels + labels2,
        loc="upper left",
        bbox_to_anchor=(1.08, 1.0),
        borderaxespad=0.0,
        framealpha=0.95,
    )
    ax.set_title(f"{ax.get_title()} - {title_suffix}")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def write_summary(path: Path, lines: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def run_lie_solver(
    experiment: Experiment,
    experiment_dir: Path,
    device: str,
    overwrite: bool,
) -> None:
    solver_dir = experiment_dir / "lie_generators"
    prepare_directory(
        solver_dir,
        overwrite=overwrite,
        description=f"Lie Generators output for {experiment.name}",
    )

    problem = clone_problem(experiment.problem)
    solver = LieGeneratorsPINN(problem=problem, u_true=experiment.field_true, device=device)

    initial_pred = tensor_to_numpy(solver.field())
    initial_rmse = compute_rmse(experiment.field_true, initial_pred)

    start_time = time.time()
    solver.solve()
    elapsed = time.time() - start_time

    final_pred = tensor_to_numpy(solver.field())
    final_rmse = compute_rmse(experiment.field_true, final_pred)

    train_iterations = len(solver.loss_history["train"]["total"])
    param_count = count_trainable_parameters(solver.model)
    flops = estimate_flops(param_count, train_iterations, derivative_order=1)

    torch.save(solver.best_model_state, solver_dir / "model_state.pt")
    np.savez(
        solver_dir / "solution.npz",
        z=np.asarray(problem.z),
        x=np.asarray(problem.x),
        field_true=experiment.field_true,
        field_pred=final_pred,
    )

    plot_path = save_permittivity_plot(
        problem=problem,
        z=np.asarray(problem.z),
        field_true=experiment.field_true,
        field_pred=final_pred,
        path=solver_dir / "permittivity.png",
        title_suffix="Lie Generators PINN",
    )

    loss_history = convert_loss_history(solver.loss_history)
    train_total = loss_history.get("train", {}).get("total", [])
    val_total = loss_history.get("val", {}).get("total", [])
    summary_lines = [
        f"Experiment: {experiment.name}",
        f"Profile: {experiment.description}",
        f"Wavelength: {experiment.wavelength:.4f}",
        "Solver: LieGeneratorsPINN",
        f"RMSE start: {initial_rmse:.6e}",
        f"RMSE end:   {final_rmse:.6e}",
        f"Final train loss: {train_total[-1]:.6e}" if train_total else "Final train loss: n/a",
        f"Final val loss: {val_total[-1]:.6e}" if val_total else "Final val loss: n/a",
        f"Train iterations: {train_iterations}",
        f"Elapsed time (s): {elapsed:.2f}",
        f"Estimated FLOPs: {flops}",
        f"Plot: {plot_path.name}",
    ]
    write_summary(solver_dir / "summary.txt", summary_lines)

    metadata = {
        "experiment": experiment.name,
        "solver": "LieGeneratorsPINN",
        "device": device,
        "metrics": {
            "rmse_start": initial_rmse,
            "rmse_end": final_rmse,
            "train_iterations": train_iterations,
            "elapsed_seconds": elapsed,
            "flops_estimate": flops,
        },
        "loss_history": loss_history,
        "artifacts": {
            "solution": "solution.npz",
            "model_state": "model_state.pt",
            "summary": "summary.txt",
            "permittivity_plot": plot_path.name,
        },
    }
    with (solver_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(serialize_metadata(metadata), handle, indent=2)


def run_helmholtz_solver(
    experiment: Experiment,
    experiment_dir: Path,
    device: str,
    boundary_thicknesses: Sequence[float],
    overwrite: bool,
) -> None:
    solver_root = experiment_dir / "helmholtz_direct"
    solver_root.mkdir(parents=True, exist_ok=True)

    for thickness in boundary_thicknesses:
        run_dir = solver_root / f"boundary_{int(thickness * 100):03d}"
        prepare_directory(
            run_dir,
            overwrite=overwrite,
            description=(
                f"Helmholtz (boundary={thickness:.2f}) output for {experiment.name}"
            ),
        )

        problem = clone_problem(experiment.problem)
        solver = HelmholtzDirectPINN(
            problem=problem,
            boundary_thickness=thickness,
            u_true=experiment.field_true,
            device=device,
        )

        initial_pred = tensor_to_numpy(solver.field())
        initial_rmse = compute_rmse(experiment.field_true, initial_pred)

        start_time = time.time()
        solver.solve()
        elapsed = time.time() - start_time
        final_pred = tensor_to_numpy(solver.field())
        final_rmse = compute_rmse(experiment.field_true, final_pred)

        train_iterations = len(solver.loss_history["train"]["total"])
        param_count = count_trainable_parameters(solver.model)
        flops = estimate_flops(param_count, train_iterations, derivative_order=2)

        torch.save(solver.best_model_state, run_dir / "model_state.pt")
        np.savez(
            run_dir / "solution.npz",
            z=np.asarray(problem.z),
            x=np.asarray(problem.x),
            field_true=experiment.field_true,
            field_pred=final_pred,
            boundary_thickness=np.asarray([thickness]),
        )

        plot_path = save_permittivity_plot(
            problem=problem,
            z=np.asarray(problem.z),
            field_true=experiment.field_true,
            field_pred=final_pred,
            path=run_dir / "permittivity.png",
            title_suffix=f"Helmholtz PINN (boundary={thickness:.2f})",
        )

        loss_history = convert_loss_history(solver.loss_history)
        train_total = loss_history.get("train", {}).get("total", [])
        val_total = loss_history.get("val", {}).get("total", [])
        summary_lines = [
            f"Experiment: {experiment.name}",
            f"Profile: {experiment.description}",
            f"Wavelength: {experiment.wavelength:.4f}",
            "Solver: HelmholtzDirectPINN",
            f"Boundary thickness: {thickness:.4f}",
            f"RMSE start: {initial_rmse:.6e}",
            f"RMSE end:   {final_rmse:.6e}",
            f"Final train loss: {train_total[-1]:.6e}" if train_total else "Final train loss: n/a",
            f"Final val loss: {val_total[-1]:.6e}" if val_total else "Final val loss: n/a",
            f"Train iterations: {train_iterations}",
            f"Elapsed time (s): {elapsed:.2f}",
            f"Estimated FLOPs: {flops}",
            f"Plot: {plot_path.name}",
        ]
        write_summary(run_dir / "summary.txt", summary_lines)

        metadata = {
            "experiment": experiment.name,
            "solver": "HelmholtzDirectPINN",
            "device": device,
            "boundary_thickness": thickness,
            "metrics": {
                "rmse_start": initial_rmse,
                "rmse_end": final_rmse,
                "train_iterations": train_iterations,
                "elapsed_seconds": elapsed,
                "flops_estimate": flops,
            },
            "loss_history": loss_history,
            "artifacts": {
                "solution": "solution.npz",
                "model_state": "model_state.pt",
                "summary": "summary.txt",
                "permittivity_plot": plot_path.name,
            },
        }
        with (run_dir / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(serialize_metadata(metadata), handle, indent=2)


def process_experiments(
    input_dir: Path,
    output_dir: Path,
    solvers: Sequence[str],
    device: str,
    boundary_thicknesses: Sequence[float],
    overwrite: bool,
) -> None:
    experiments = list(iter_experiments(input_dir))
    if not experiments:
        print(f"No experiments found in '{input_dir}'.")
        return

    for experiment in experiments:
        prepare_directory(
            output_dir / experiment.name,
            overwrite=overwrite,
            description=f"Experiment output for {experiment.name}",
        )

    if "lie" in solvers:
        for experiment in experiments:
            run_lie_solver(
                experiment=experiment,
                experiment_dir=output_dir / experiment.name,
                device=device,
                overwrite=overwrite,
            )

    if "helmholtz" in solvers:
        for experiment in experiments:
            run_helmholtz_solver(
                experiment=experiment,
                experiment_dir=output_dir / experiment.name,
                device=device,
                boundary_thicknesses=boundary_thicknesses,
                overwrite=overwrite,
            )

    for experiment in experiments:
        print(f"Finished {experiment.name} (solvers: {', '.join(solvers)})")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PINN solvers on stored 1D plasma experiments."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("experiments") / "semi_analytical_database",
        help="Directory with semi-analytical experiments.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments") / "pinn_database",
        help="Directory where solver artefacts will be stored.",
    )
    parser.add_argument(
        "--solvers",
        type=str,
        nargs="+",
        choices=SOLVER_CHOICES,
        default=list(SOLVER_CHOICES),
        help="Subset of solvers to run.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device identifier (e.g., cpu, cuda, cuda:0).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the entire output directory if it already exists.",
    )
    parser.add_argument(
        "--boundary-thickness",
        type=float,
        nargs="+",
        help="Custom list of boundary thickness values for the Helmholtz solver.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    boundary_thicknesses = (
        tuple(args.boundary_thickness)
        if args.boundary_thickness is not None
        else DEFAULT_BOUNDARY_THICKNESSES
    )

    prepare_directory(
        args.output_dir,
        overwrite=args.overwrite,
        description="Output root",
    )

    process_experiments(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        solvers=tuple(args.solvers),
        device=args.device,
        boundary_thicknesses=boundary_thicknesses,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
