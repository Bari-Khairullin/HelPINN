"""Run one experiment and commit its result as an atomic checkpoint."""

from datetime import datetime, timezone
from dataclasses import asdict
import hashlib
from time import perf_counter

import numpy as np
import torch

from helpinn.benchmark import relative_l2, train
from helpinn.torch.pipelines.local_riccati import solve_local_riccati
from scripts.run_pinn_pipelines import dump, save_arrays


def initialize():
    torch.set_num_threads(1)


def reference_path(archive, critical_refs, case, job):
    if job.critical:
        folder = critical_refs
    else:
        folder = archive / ("reference-midpoint" if case.profile in ("linear", "exponential")
                            else "reference")
    return folder / f"{case.name}.npz"


def evaluate(root, config, job, case, reference):
    output = root / "jobs" / f"{job.id}.json"
    started = perf_counter()
    row = {**asdict(job), "id": job.id, "profile": case.profile, "regime": case.regime,
           "reference": reference.name,
           "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        row["reference_sha256"] = hashlib.sha256(reference.read_bytes()).hexdigest()
        with np.load(reference) as data:
            z, expected, powers = data["z"], data["field"], data["powers"]
        if not np.isfinite(expected).all() or not np.isfinite(powers).all():
            raise FloatingPointError("Nonfinite reference")
        epsilon = {"uniform": 0.0, "causal": 10.0}.get(job.variant)
        if job.method == "local":
            field, amplitudes = solve_local_riccati(case, z, causal_epsilon=epsilon, audit=row)
        else:
            variant = "baseline" if epsilon is not None else job.variant
            field, amplitudes, optimization, reconstruction = train(
                case, z, config, job.method, variant, job.seed, "cpu",
                causal_epsilon=epsilon, audit=row,
            )
            row.update(optimization_s=optimization, reconstruction_s=reconstruction)
        error = relative_l2(field, expected)
        power_errors = np.abs(case.powers(*amplitudes) - powers)
        if not np.isfinite(error) or not np.isfinite(power_errors).all():
            raise FloatingPointError("Nonfinite prediction error")
        row.update(zip(("error_R", "error_T", "error_A"), power_errors.tolist()))
        row.update(status="ok", relative_field_l2=error, passes_1pct=bool(error <= 0.01))
        save_arrays(output.with_suffix(".npz"), z=z, field=field, amplitudes=amplitudes)
    except (ValueError, RuntimeError, FloatingPointError, OSError) as error:
        row.update(status="failure", reason=str(error))
    row["elapsed_s"] = perf_counter() - started
    dump(output, row)
    return row
