"""Repeat the archived campaign and run the critical-density and local ablation series."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
from itertools import product
import json
import multiprocessing
from pathlib import Path
import platform

import numpy as np
import torch

from helpinn.benchmark import Case, TEProblem, plasma_reference, relative_l2, train
from helpinn.torch.pipelines.local_riccati import solve_local_riccati
from scripts.run_pinn_pipelines import PLASMA_COMMIT, PROFILES, case_grid, dump, save_arrays
from tools.refine_references import MidpointCase


def max_gap(grid):
    return float(np.max(np.diff(np.unique(grid))))


def critical_reference(case, folder):
    path = folder / f"{case.name}.npz"
    status = path.with_suffix(".json")
    if not status.exists():
        z = case_grid(case)
        grid, _ = case.reference_nodes(128)
        record = {"reference_gap": max_gap(grid)}
        try:
            field, amplitudes, warnings = plasma_reference(case, z, 128, exact_zero_te=True)
            powers = case.powers(*amplitudes)
            if not np.isfinite(field).all() or not np.isfinite(powers).all():
                raise FloatingPointError(f"Nonfinite PlasmaTorch reference: {warnings}")
            save_arrays(path, z=z, field=field, powers=powers, reference_grid=grid)
            record.update(status="ok", warnings=warnings)
        except (FloatingPointError, RuntimeError, ValueError) as error:
            record.update(status="reference_failure", reason=str(error))
        dump(status, record)
    return path


def run(task):
    root, archive, config, case, job = task
    output = root / "jobs" / (job["id"] + ".json")
    if output.exists():
        return
    row = {**asdict(case), **job}
    try:
        if job["series"] == "critical":
            reference = critical_reference(case, root / "reference")
            ref_info = json.loads(reference.with_suffix(".json").read_text())
            row["reference_gap"] = ref_info["reference_gap"]
            if ref_info["status"] != "ok":
                row.update(ref_info)
        else:
            smooth = case.profile in ("linear", "exponential")
            folder = "reference-midpoint" if smooth else "reference"
            reference = archive / folder / f"{case.name}.npz"
            ref_info = json.loads(reference.with_suffix(".json").read_text())
            reference_case = MidpointCase(**asdict(case)) if smooth else case
            grid, _ = reference_case.reference_nodes(ref_info["reference_resolution"])
            row["reference_gap"] = max_gap(grid)
        z = case_grid(case)
        expected = None
        if reference.exists():
            with np.load(reference) as data:
                z, expected, powers = data["z"], data["field"], data["powers"]
        row.update(reference=str(reference), evaluation_gap=max_gap(z))
        if job["method"] == "local":
            field, amplitudes = solve_local_riccati(
                case, z, width=job["width"], cells_per_wavelength=job["cells"], audit=row)
        else:
            x = TEProblem(case, config["collocation"]).x
            evaluation = z.astype(np.float32)
            if job["method"] == "lie":
                x = x[-1] - x[::-1]
                row["quadrature_gap"] = max_gap(evaluation[-1] - evaluation[::-1])
            row["collocation_gap"] = max_gap(x)
            row["evaluation_gap"] = max(max_gap(evaluation), row["evaluation_gap"])
            field, amplitudes, optimization, reconstruction = train(
                case, z, config, job["method"], job["variant"], job["seed"], "cpu")
            row.update(optimization_s=optimization, reconstruction_s=reconstruction)
        for key in ("reference_gap", "evaluation_gap", "collocation_gap", "quadrature_gap"):
            if row.get(key, 0) > case.wavelength / 8 + 1e-12:
                raise ValueError(f"{key} exceeds lambda/8")
        if not np.isfinite(field).all() or not np.isfinite(amplitudes).all():
            raise FloatingPointError("Nonfinite PINN output")
        if expected is not None:
            row.update(status="ok", relative_field_l2=relative_l2(field, expected))
            row.update(zip(("error_R", "error_T", "error_A"),
                           np.abs(case.powers(*amplitudes) - powers).tolist()))
            row["passes_1pct"] = row["relative_field_l2"] <= 0.01
        save_arrays(output.with_suffix(".npz"), z=z, field=field, amplitudes=amplitudes)
    except (ValueError, RuntimeError, FloatingPointError, OSError) as error:
        row.update(status="failure", reason=str(error))
    dump(output, row)


def initialize():
    torch.set_num_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    archive, root = args.archive.resolve(), args.output.resolve()
    archived_manifest = (archive / "manifest.json").read_bytes()
    manifest = json.loads(archived_manifest)
    config = manifest["config"]
    cases = {name: Case(**row) for name, row in manifest["cases"].items()}
    jobs = [{**job, "series": "benchmark"} for job in manifest["jobs"]]
    pilots = {job["case"] for job in jobs if job["pilot"]}
    ablations = sorted({job["case"] for job in jobs if job["variant"] != "baseline"})
    assert (len(cases), len(jobs), len(pilots), len(ablations)) == (256, 2112, 12, 24)

    def local(name, series, width=10, cells=4, repeat=0):
        return dict(id=f"{series}--{name}--local--{width}--{cells}--{repeat}",
                    case=name, series=series, method="local", width=width, cells=cells,
                    repeat=repeat, pilot=series == "benchmark" and name in pilots)

    jobs.extend(local(name, "benchmark") for name in cases)
    for profile, density, collision, thickness in product(
        PROFILES, (0.95, 0.99, 1., 1.01, 1.05), (0., 1e-4, 1e-2), (3, 6)
    ):
        name = f"{profile}-n{density:g}-nu{collision:g}-L{thickness}"
        case_type = MidpointCase if profile in ("linear", "exponential") else Case
        cases[name] = case_type(name, profile, "critical", thickness, density, collision)
        jobs.append(local(name, "critical"))
    jobs.extend(local(name, "ablation", width, cells, repeat)
                for name, (width, cells), repeat in product(
                    ablations, ((10, 4), (6, 4), (14, 4), (10, 2), (10, 8)), range(3)))
    for folder in ("jobs", "reference"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    output_manifest = dict(
        archive=str(archive), config=config, device="cpu", host=platform.platform(),
        torch=str(torch.__version__), numpy=np.__version__, threads=1,
        critical_reference_resolution=128, plasmatorch=PLASMA_COMMIT,
        archive_manifest_sha256=hashlib.sha256(archived_manifest).hexdigest(),
        critical_zero_permittivity="normal TE, physical-basis step at zero longitudinal wavenumber",
        cases={name: asdict(case) for name, case in cases.items()}, jobs=jobs)
    path = root / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text())
        archive_digest = output_manifest["archive_manifest_sha256"]
        if previous.get("archive_manifest_sha256", archive_digest) != archive_digest:
            parser.error("Archived manifest changed; use a fresh destination")
        for key in ("archive", "config", "cases", "jobs", "device", "host", "torch", "numpy"):
            if previous[key] != output_manifest[key]:
                parser.error(f"{path} has incompatible {key}; use a fresh destination")
    dump(path, output_manifest)
    initialize()
    stages = ("pilot", "benchmark", "critical", "ablation")
    for stage in stages:
        selected = [job for job in jobs if (job["pilot"] if stage == "pilot" else
                    job["series"] == stage and not job["pilot"])]
        tasks = [(root, archive, config, cases[job["case"]], job) for job in selected]
        print(f"{stage}: {len(tasks)}", flush=True)
        if stage == "ablation":
            for task in tasks:
                run(task)
            print(f"{stage}: {len(tasks)}/{len(tasks)}", flush=True)
        else:
            with ProcessPoolExecutor(args.workers, initializer=initialize,
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                for index, _ in enumerate(pool.map(run, tasks), 1):
                    if index % 24 == 0 or index == len(tasks):
                        print(f"{stage}: {index}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
