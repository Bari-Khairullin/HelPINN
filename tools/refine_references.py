"""Recompute smooth profiles as piecewise-constant midpoint cells in PlasmaTorch."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

from helpinn.benchmark import Case, checked_reference, relative_l2
from scripts.run_pinn_pipelines import case_grid, dump, save_arrays


class MidpointCase(Case):
    def reference_nodes(self, points_per_wavelength):
        grids, values = [], []
        for start, end, epsilon in self.segments():
            count = max(1, int(np.ceil((end - start) / self.wavelength * points_per_wavelength)))
            z = np.linspace(start, end, count + 1)
            midpoint = (z[:-1] + z[1:]) / 2
            grids.append(np.column_stack((z[:-1], z[1:])).ravel())
            values.append(np.repeat(epsilon(midpoint), 2))
        z, eps = np.concatenate(grids), np.concatenate(values)
        indices = np.r_[0, np.arange(z.size), z.size - 1]
        return z[indices], eps[indices]


def refine(args):
    case, config, root = args
    output = root / "reference-midpoint" / f"{case.name}.json"
    if output.exists():
        return
    z = case_grid(case)
    try:
        field, powers, amplitudes, checks = checked_reference(
            case, z, config["reference_points_per_wavelength"], config["reference_tolerance"],
        )
    except FloatingPointError as error:
        dump(output, {"status": "invalid_reference", "reason": str(error)})
        return
    save_arrays(output.with_suffix(".npz"), z=z, field=field, epsilon=case.epsilon(z),
                powers=powers, amplitudes=amplitudes)
    checks.update(status="ok", discretization="piecewise-constant midpoint cells")
    previous = root / "reference" / f"{case.name}.npz"
    if previous.exists():
        with np.load(previous) as prior:
            checks["native_field_difference"] = relative_l2(prior["field"], field)
            checks["native_power_difference"] = float(np.max(np.abs(prior["powers"] - powers)))
    dump(output, checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text())
    output = args.root / "reference-midpoint"
    output.mkdir(exist_ok=True)
    jobs = [(MidpointCase(**record), manifest["config"], args.root)
            for record in manifest["cases"].values()
            if record["profile"] in ("linear", "exponential")]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for index, _ in enumerate(pool.map(refine, jobs), 1):
            if index % 16 == 0:
                print(f"Midpoint references {index}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
