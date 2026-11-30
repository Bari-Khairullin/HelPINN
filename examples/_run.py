"""Shared driver for the three migrated notebook examples."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from helpinn.benchmark import checked_reference, relative_l2, tm_case, train
from scripts.benchmark_inputs import case_grid, generate_cases, load_config, save_arrays


def run(method):
    parser = argparse.ArgumentParser(description=f"Run the {method} HelPINN example.")
    parser.add_argument("--config", type=Path, help="optional TOML overrides for the built-in defaults")
    parser.add_argument("--case", default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/examples") / method)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = load_config(args.config)
    cases = generate_cases(config)
    case_name = args.case or ("tm-critical-angle" if method == "fit" else "slab-under-00")
    case = tm_case() if case_name == "tm-critical-angle" else cases[case_name]
    z = case_grid(case)
    reference, powers, reference_amplitudes, info = checked_reference(
        case, z, config["reference_points_per_wavelength"], config["reference_tolerance"],
    )
    field, amplitude, training_s, prediction_s = train(
        case, z, config, method, "baseline", args.seed, args.device, target=reference,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    save_arrays(args.output / "fields.npz", z=z, field=field, reference=reference)
    metrics = {
        "case": case.name, "method": method, "seed": args.seed, "device": args.device,
        "relative_field_l2": relative_l2(field, reference),
        "training_s": training_s, "prediction_s": prediction_s, "reference": info,
        "reference_powers_RTA": powers.tolist(),
        "reference_abs_amplitudes": np.abs(reference_amplitudes).tolist(),
    }
    if amplitude is not None:
        metrics["predicted_powers_RTA"] = case.powers(*amplitude).tolist()
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    fig, axis = plt.subplots(figsize=(7, 3))
    axis.plot(z / case.wavelength, abs(reference), label="PlasmaTorch")
    axis.plot(z / case.wavelength, abs(field), "--", label=method)
    axis.set(xlabel="z / wavelength", ylabel="Field magnitude")
    axis.legend()
    fig.savefig(args.output / "field.png", dpi=150, bbox_inches="tight")
    print(json.dumps(metrics, indent=2))
