"""Evaluate the physics-only local Riccati PINN on saved PlasmaTorch references."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from helpinn.benchmark import Case, relative_l2
from helpinn.torch.pipelines.local_riccati import solve_local_riccati
from scripts.run_pinn_pipelines import case_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="directory with manifest.json and references")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="evaluate the existing 12-case pilot")
    args = parser.parse_args()
    manifest = json.loads((args.benchmark / "manifest.json").read_text())
    pilot = {job["case"] for job in manifest["jobs"] if job["pilot"]}
    results = []
    for name, metadata in sorted(manifest["cases"].items()):
        if args.pilot and name not in pilot:
            continue
        case = Case(**metadata)
        z = case_grid(case)
        field, amplitudes = solve_local_riccati(case, z)

        reference = args.benchmark / "reference-midpoint" / f"{name}.npz"
        if not reference.is_file():
            reference = args.benchmark / "reference" / reference.name
        with np.load(reference) as data:
            if not np.array_equal(data["z"], z):
                raise ValueError(f"{name}: saved reference does not match the benchmark grid")
            error = relative_l2(field, data["field"])
            power_error = np.abs(case.powers(*amplitudes) - data["powers"])

        results.append({
            "case": name,
            "profile": case.profile,
            "regime": case.regime,
            "reference": reference.parent.name,
            "relative_field_l2": error,
            "abs_reflection_error": power_error[0],
            "abs_transmission_error": power_error[1],
            "abs_absorption_error": power_error[2],
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    errors = [row["relative_field_l2"] for row in results]
    passed = sum(error <= 0.01 for error in errors)
    print(f"{passed}/{len(errors)} at or below 1%; median {median(errors):.4%}; max {max(errors):.4%}")
    return int(passed != len(errors))


if __name__ == "__main__":
    raise SystemExit(main())
