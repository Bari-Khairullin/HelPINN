"""Archived benchmark cases and deterministic campaign subsets."""

from dataclasses import dataclass
from itertools import product
import json

from helpinn.benchmark import Case
from scripts.run_pinn_pipelines import PROFILES
from tools.refine_references import MidpointCase

ARCHITECTURE = ("depth", "activation", "initialization")
CAUSAL = ("causal_direct", "causal_global_riccati", "causal_local_riccati")
COLLISIONS = (0.0, 0.0001, 0.01)


@dataclass(frozen=True)
class Job:
    name: str
    method: str
    variant: str
    seed: int | None
    critical: bool

    @property
    def id(self):
        return f"{self.name}--{self.method}--{self.variant}--{self.seed}"

    @property
    def timing_group(self):
        return self.method, self.variant, self.critical


def read_cases(archive):
    manifest = json.loads((archive / "manifest.json").read_text())
    cases = {name: Case(**row) for name, row in manifest["cases"].items()}
    balanced = {job["case"] for job in manifest["jobs"] if job["pilot"]}
    architecture = {job["case"] for job in manifest["jobs"] if job["variant"] == "depth"}
    critical = set()
    for profile, density, collision in product(PROFILES, (0.99, 1.01), COLLISIONS):
        name = f"{profile}-n{density:g}-nu{collision:g}-L6"
        case_type = MidpointCase if profile in ("linear", "exponential") else Case
        cases[name] = case_type(name, profile, "critical", 6, density, collision)
        critical.add(name)
    # Choose three of six critical cases per profile, rotating omissions across profiles.
    critical_balanced = set()
    for index, profile in enumerate(PROFILES):
        for offset in range(3):
            density = (0.99, 1.01)[(index + offset) % 2]
            critical_balanced.add(f"{profile}-n{density:g}-nu{COLLISIONS[offset]:g}-L6")
    assert len(architecture) == 24 and len(balanced) == len(critical_balanced) == 12
    return manifest["config"], cases, architecture, critical, balanced | critical_balanced


def make_studies(config, architecture, critical):
    seeds = config["seeds"]
    studies = {}
    for study in ARCHITECTURE:
        studies[study] = {
            Job(name, method, variant, seed, False)
            for name, method, variant, seed in product(
                architecture, ("direct", "lie"), ("baseline", study), seeds
            )
        }
    for study, method in zip(CAUSAL, ("direct", "lie", "local")):
        studies[study] = {
            Job(name, method, variant, seed, name in critical)
            for name, variant, seed in product(
                architecture | critical, ("uniform", "causal"), [None] if method == "local" else seeds
            )
        }
    return studies
