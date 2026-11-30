"""Case generation and atomic output helpers for the examples and campaign."""

import itertools
import json
import os
import tomllib

import numpy as np

from helpinn.benchmark import Case


PROFILES = ("slab", "linear", "step", "exponential")
REGIMES = {"under": (21, 0.2, 0.8), "near": (22, 0.9, 1.1), "over": (21, 1.2, 3)}


DEFAULT_CONFIG = {
    "sampler_seed": 252200743,
    "seeds": (17, 37, 71),
    "collocation": 192,
    "reference_points_per_wavelength": 64,
    "reference_tolerance": 0.003,
    "adam_steps": 300,
    "lbfgs_steps": 20,
    "width": 32,
    "depth": 4,
}


def load_config(path=None):
    config = {**DEFAULT_CONFIG, "seeds": list(DEFAULT_CONFIG["seeds"])}
    if path is not None:
        config.update(tomllib.loads(path.read_text()))
    return config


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


def generate_cases(config):
    rng = np.random.default_rng(config["sampler_seed"])
    cases = {}
    for profile, (regime, (count, low, high)) in itertools.product(PROFILES, REGIMES.items()):
        # Preserve the archived generator's random stream for the example cases.
        rng.choice(count, 2, replace=False)
        for index in range(count):
            name = f"{profile}-{regime}-{index:02}"
            cases[name] = Case(
                name, profile, regime, float(rng.uniform(0.7, 3)),
                float(rng.uniform(low, high)), float(10**rng.uniform(-3, -0.5)),
            )
    return cases
