"""Generate and run the benchmark. Results are stored outside source control."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import tomllib

import numpy as np
import torch

from helpinn.benchmark import (
    Case, checked_reference, plasma_reference, relative_l2, tm_case, train,
)

PROFILES = ("slab", "linear", "step", "exponential")
REGIMES = {"under": (21, 0.2, 0.8), "near": (22, 0.9, 1.1), "over": (21, 1.2, 3)}
METHODS = ("direct", "lie")
VARIANTS = ("depth", "activation", "initialization", "adaptive")
PINN_VERSION = 1
PLASMA_COMMIT = "0cfc6c186b173bd8826c5a1c3802221d08ea18e7"


def dump(path, value):
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_arrays(path, **arrays):
    temp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def case_grid(case):
    return np.linspace(0, case.length, max(513, int(128 * case.length / case.wavelength) + 1))


def generate(config):
    rng = np.random.default_rng(config["sampler_seed"])
    cases, pilot, ablations = {}, set(), set()
    for profile, (regime, (count, low, high)) in itertools.product(PROFILES, REGIMES.items()):
        chosen = rng.choice(count, 2, replace=False)
        for index in range(count):
            name = f"{profile}-{regime}-{index:02}"
            cases[name] = Case(
                name, profile, regime, float(rng.uniform(0.7, 3)),
                float(rng.uniform(low, high)), float(10**rng.uniform(-3, -0.5)),
            )
            if index == chosen[0]:
                pilot.add(name)
            if index in chosen:
                ablations.add(name)
    jobs = []
    for case_name in cases:
        variants = ("baseline", *VARIANTS) if case_name in ablations else ("baseline",)
        for method, variant, seed in itertools.product(METHODS, variants, config["seeds"]):
            jobs.append({
                "id": f"{case_name}--{method}--{variant}--{seed}",
                "case": case_name, "method": method, "variant": variant,
                "seed": seed, "pilot": case_name in pilot and variant == "baseline",
            })
    assert len(cases) == 256 and len(jobs) == 2112 and len(pilot) == 12
    return cases, jobs


def git_revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or os.environ.get("HELPINN_REVISION")


def source_digest():
    digest = hashlib.sha256()
    for path in sorted([*Path("helpinn").rglob("*.py"), *Path("scripts").glob("*.py")]):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare_output(root, config, cases, jobs):
    root.mkdir(parents=True, exist_ok=True)
    for folder in ("reference", "jobs", "figures"):
        (root / folder).mkdir(exist_ok=True)
    path = root / "manifest.json"
    manifest = {
        "config": config, "format_version": PINN_VERSION, "plasmatorch": PLASMA_COMMIT,
        "revision": git_revision(), "source_sha256": source_digest(),
        "cases": {name: asdict(case) for name, case in cases.items()}, "jobs": jobs,
    }
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"{path} differs from this code/configuration. Use a fresh output directory.")
    dump(path, manifest)


def verify_reference():
    vacuum = Case("vacuum", "slab", "test", 0.7, 0, 0)
    z = case_grid(vacuum)
    field, amplitudes, _ = plasma_reference(vacuum, z, 128)
    np.testing.assert_allclose(field, np.exp(2j * np.pi * z), atol=4e-4)
    np.testing.assert_allclose(amplitudes, [0, np.exp(2j * np.pi * z[-1])], atol=1e-10)

    slab = replace(vacuum, density=0.4, collision=0.1)
    _, amplitudes, _ = plasma_reference(slab, z, 64)
    k0 = 2 * np.pi
    k = k0 * np.sqrt(1 - slab.density / (1 + 1j * slab.collision))
    sine, cosine = np.sin(k * slab.thickness), np.cos(k * slab.thickness)
    denominator = cosine - 0.5j * (k / k0 + k0 / k) * sine
    r = 0.5j * (k / k0 - k0 / k) * sine / denominator
    t = np.exp(1j * k0 * (slab.left + slab.right)) / denominator
    np.testing.assert_allclose(amplitudes, [r * np.exp(2j * k0 * slab.left), t], atol=1e-10)

    case = tm_case()
    z = case_grid(case)
    field, amplitudes, _ = plasma_reference(case, z, 32)
    np.testing.assert_allclose(case.powers(*amplitudes), [1, 0, 0], atol=1e-8)
    decay = 2 * np.pi / case.wavelength * np.sqrt(case.eps_in * np.sin(case.angle)**2 - 1)
    points = np.array([case.left + case.wavelength, case.left + 2 * case.wavelength])
    values = np.interp(points, z, field)
    np.testing.assert_allclose(abs(values[1] / values[0]), np.exp(-decay * case.wavelength), rtol=1e-4)
    print("PlasmaTorch checks passed: vacuum, lossy slab, TM above critical angle.", flush=True)


def reference_job(args):
    case, config, folder = args
    result = folder / f"{case.name}.json"
    arrays = folder / f"{case.name}.npz"
    if result.exists():
        return
    torch.set_num_threads(1)
    z = case_grid(case)
    try:
        field, powers, amplitudes, metrics = checked_reference(
            case, z, config["reference_points_per_wavelength"], config["reference_tolerance"],
        )
    except FloatingPointError as error:
        dump(result, {"status": "invalid_reference", "reason": str(error)})
        return
    save_arrays(arrays, z=z, field=field, epsilon=case.epsilon(z),
                powers=powers, amplitudes=amplitudes)
    dump(result, {"status": "ok", **metrics})


def run_job(root, config, case, job, device):
    output = root / "jobs" / f"{job['id']}.json"
    if output.exists():
        return
    reference = json.loads((root / "reference" / f"{case.name}.json").read_text())
    metrics = {**job, "device": device, "reference": reference}
    try:
        z = case_grid(case)
        field, amplitudes, training_s, prediction_s = train(
            case, z, config, job["method"], job["variant"], job["seed"], device,
        )
        powers = case.powers(*amplitudes)
        arrays = {"field": field, "z": z, "amplitudes": amplitudes, "powers": powers}
        metrics.update(status="ok", training_s=training_s, prediction_s=prediction_s)
        if reference["status"] == "ok":
            with np.load(root / "reference" / f"{case.name}.npz") as expected:
                metrics["relative_field_l2"] = relative_l2(field, expected["field"])
                errors = np.abs(powers - expected["powers"])
                metrics.update(zip(("error_R", "error_T", "error_A"), errors.tolist()))
        save_arrays(output.with_suffix(".npz"), **arrays)
    except FloatingPointError as error:
        metrics.update(status="numerical_failure", reason=str(error))
    dump(output, metrics)


def precompute(cases, config, output, workers):
    tasks = [(case, config, output / "reference") for case in cases]
    if workers == 1:
        for task in tasks:
            reference_job(task)
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for index, _ in enumerate(pool.map(reference_job, tasks), 1):
            if index % 16 == 0:
                print(f"Reference cases {index}/{len(tasks)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "manifest", "pilot", "full", "references"))
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.toml"))
    parser.add_argument("--output", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference-workers", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="Independent training shards; CPU only unless memory has been benchmarked")
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "verify":
        verify_reference()
        return
    if not 0 <= args.shard < args.workers or args.reference_workers < 1:
        parser.error("invalid shard or worker count")
    config = tomllib.loads(args.config.read_text())
    cases, jobs = generate(config)
    prepare_output(args.output, config, cases, jobs)
    if args.stage == "manifest":
        print(f"{len(cases)} cases, {len(jobs)} training jobs")
        return
    if args.stage == "pilot":
        jobs = [job for job in jobs if job["pilot"]]
    if args.stage == "references":
        precompute(cases.values(), config, args.output, args.reference_workers)
        return
    selected_cases = {job["case"]: cases[job["case"]] for job in jobs[args.shard::args.workers]}
    meta = {
        "host": platform.node(), "torch": torch.__version__, "numpy": np.__version__,
        "device": args.device,
    }
    if args.device.startswith("cuda"):
        meta["accelerator"] = torch.cuda.get_device_name(args.device)
    dump(args.output / f"environment-{args.stage}-{args.shard}-{args.device}.json", meta)
    precompute(selected_cases.values(), config, args.output, args.reference_workers)
    shard = jobs[args.shard::args.workers]
    for index, job in enumerate(shard, 1):
        run_job(args.output, config, cases[job["case"]], job, args.device)
        if index % 12 == 0 or index == len(shard):
            print(f"{args.stage} shard {args.shard} training {index}/{len(shard)}", flush=True)


if __name__ == "__main__":
    main()
