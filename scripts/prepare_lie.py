"""Generate inputs and PlasmaTorch reference fields for the paired benchmark."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from helpinn.benchmark import Case, checked_reference, plasma_reference
from scripts.benchmark_inputs import REGIMES, case_grid, dump, load_config, save_arrays
from scripts.lie_cases import CASES
from tools.refine_references import MidpointCase


def make_manifest():
    config = load_config()
    del config["seeds"]
    arms = {
        "baseline": {},
        "longer": {"adam_steps": 1200, "lbfgs_steps": 100},
        "silu": {"adam_steps": 1200, "lbfgs_steps": 100},
        "hard_boundary": {"adam_steps": 1200, "lbfgs_steps": 100},
        "spectral": {"adam_steps": 1600, "lbfgs_steps": 140, "width": 48},
    }
    cases = []
    for name, thickness, density, collision in CASES:
        profile, label, _ = name.split("-", 2)
        regime = label if label in REGIMES else "critical"
        case = Case(name, profile, regime, thickness, density, collision)
        cases.append({"case": asdict(case)})
    return {
        "seed": 17,
        "config": config,
        "arms": arms,
        "cases": cases,
        "pilot": [record["case"]["name"] for record in cases[:2]],
        "runs": len(cases) * len(arms),
    }


def write_reference(case, config, destination):
    z = case_grid(case)
    model = MidpointCase(**asdict(case)) if case.profile in ("linear", "exponential") else case
    if case.regime == "critical":
        field, amplitudes, _ = plasma_reference(model, z, 128, exact_zero_te=True)
        powers = case.powers(*amplitudes)
    else:
        field, powers, _, _ = checked_reference(
            model, z, config["reference_points_per_wavelength"], config["reference_tolerance"],
        )
    if not np.isfinite(field).all() or not np.isfinite(powers).all():
        raise FloatingPointError(f"Nonfinite PlasmaTorch reference for {case.name}")
    save_arrays(destination, z=z, field=field, powers=powers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot-only", action="store_true", help="generate only the two pilot references")
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = make_manifest()
    reference = args.root / "reference"
    reference.mkdir(parents=True, exist_ok=True)
    manifest_path = args.root / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            parser.error("existing manifest differs; use a fresh output directory")
    else:
        dump(manifest_path, manifest)
    records = manifest["cases"][:2] if args.pilot_only else manifest["cases"]
    for record in records:
        case = Case(**record["case"])
        destination = reference / f"{case.name}.npz"
        if not destination.exists():
            write_reference(case, manifest["config"], destination)
    print(f"{len(records)} reference fields ready in {reference}")


if __name__ == "__main__":
    main()
