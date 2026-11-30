"""Paired one-seed comparison of five Lie/Riccati PINN configurations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn

import helpinn.benchmark as benchmark
from helpinn.torch.models import FNN, ViewComplex
from scripts.benchmark_inputs import dump, save_arrays


class Spectrum(nn.Module):
    def __init__(self, carrier):
        super().__init__()
        self.register_buffer("frequencies", carrier * torch.tensor(
            [0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3]
        ))

    def forward(self, y):
        phase = y * self.frequencies
        return torch.cat((y, phase.sin(), phase.cos()), dim=-1)


class OutgoingBoundary(nn.Module):
    def __init__(self, model, carrier):
        super().__init__()
        self.model = model
        self.carrier = carrier

    def forward(self, y):
        return -torch.expm1(-self.carrier * y / 2) * self.model(y)


def build_model(carrier, config, variant, arm):
    if arm == "spectral":
        depth = config["depth"]
        model = nn.Sequential(
            Spectrum(carrier),
            FNN(21, 2, [config["width"]] * depth, [nn.SiLU() for _ in range(depth)]),
            ViewComplex(),
        )
    else:
        model = benchmark.build_model(carrier, config, variant)
    if arm in ("hard_boundary", "spectral"):
        model = OutgoingBoundary(model, carrier)
    return model


def initialize():
    torch.set_num_threads(1)


def evaluate(task, *, output_root, seed, arms):
    name, case, reference, arm, base_config = task
    output = output_root / "jobs" / f"{name}--{arm}--{seed}.json"
    if output.exists():
        return json.loads(output.read_text())
    row = dict(case=name, arm=arm, seed=seed, profile=case.profile, regime=case.regime,
               started_utc=datetime.now(timezone.utc).isoformat())
    started = perf_counter()
    try:
        row["reference_sha256"] = sha256(reference.read_bytes()).hexdigest()
        with np.load(reference) as data:
            z, expected, powers = data["z"], data["field"], data["powers"]
        config = {**base_config, **arms[arm]}
        field, amplitudes, train_s, predict_s = benchmark.train(
            case, z, config, "lie", "activation" if arm in ("silu", "spectral")
            else "baseline", seed, "cpu",
            model_factory=partial(build_model, arm=arm),
        )
        error = benchmark.relative_l2(field, expected)
        power_errors = np.abs(case.powers(*amplitudes) - powers)
        if not np.isfinite(error) or not np.isfinite(power_errors).all():
            raise FloatingPointError("Nonfinite error")
        row.update(status="ok", relative_field_l2=error, error_R=float(power_errors[0]),
                   error_T=float(power_errors[1]), error_A=float(power_errors[2]),
                   train_s=train_s, predict_s=predict_s)
        save_arrays(output.with_suffix(".npz"), z=z, field=field, amplitudes=amplitudes)
    except (ValueError, RuntimeError, FloatingPointError, OSError) as exc:
        row.update(status="failure", reason=str(exc))
    row["elapsed_s"] = perf_counter() - started
    dump(output, row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing manifest.json and reference/")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    manifest = json.loads((root / "manifest.json").read_text())
    seed, arms = manifest["seed"], manifest["arms"]
    if seed != 17 or len(arms) != 5 or len(manifest["cases"]) != 200:
        raise ValueError("Expected five configurations on 200 cases using seed 17")
    tasks = []
    for index, record in enumerate(manifest["cases"]):
        case = benchmark.Case(**record["case"])
        reference = root / "reference" / f"{case.name}.npz"
        if (not args.pilot_only or index < 2) and not reference.is_file():
            raise FileNotFoundError(reference)
        tasks.extend((case.name, case, reference, arm, manifest["config"]) for arm in arms)
    if len({(task[0], task[3]) for task in tasks}) != 1000:
        raise ValueError("Expected 1000 unique jobs")
    (root / "jobs").mkdir(exist_ok=True)
    worker = partial(evaluate, output_root=root, seed=seed, arms=arms)
    workers = args.workers
    started = perf_counter()
    rows = []
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for index, row in enumerate(pool.map(worker, tasks[:10]), 1):
            print(index, row, flush=True)
            rows.append(row)
        if any(row["status"] != "ok" for row in rows):
            raise RuntimeError("Pilot failed. Review checkpoints before continuing.")
        print("Pilot elapsed seconds:", perf_counter() - started,
              "Estimated remaining seconds:", sum(r["elapsed_s"] for r in rows) * 99 / workers,
              flush=True)
        if args.pilot_only:
            return
        for index, row in enumerate(pool.map(worker, tasks[10:]), 11):
            rows.append(row)
            if index % 20 == 0 or row["status"] != "ok":
                print(index, row, flush=True)
    summary = {}
    for arm in arms:
        selected = [r for r in rows if r["arm"] == arm]
        errors = [r.get("relative_field_l2", float("inf")) for r in selected]
        central = median(errors)
        summary[arm] = dict(runs=len(selected), failures=sum(not np.isfinite(x) for x in errors),
                            median_field_error=central if np.isfinite(central) else None)
    baseline = summary["baseline"]["median_field_error"]
    for row in summary.values():
        value = row["median_field_error"]
        row["improvement_factor"] = baseline / value if baseline and value else None
    dump(root / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
