"""Verify the paired campaign and calculate results from per-run checkpoints."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


def load_results(root, reference_root):
    manifest = json.loads((root / "manifest.json").read_text())
    cases = {item["case"]["name"]: item for item in manifest["cases"]}
    if len(cases) != len(manifest["cases"]) or len(cases) != 200:
        raise ValueError("Expected 200 distinct physical cases")
    arms = tuple(manifest["arms"])
    seed = manifest["seed"]
    if len(arms) != 5 or "baseline" not in arms or seed != 17 or manifest["runs"] != 1000:
        raise ValueError("Unexpected configuration count, baseline, seed, or run count")

    jobs = root / "jobs"
    expected = {f"{name}--{arm}--{seed}": (name, arm) for name in cases for arm in arms}
    found = {path.stem: path for path in jobs.glob("*.json")}
    missing = expected.keys() - found.keys()
    extra = found.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"{len(missing)} checkpoints missing, {len(extra)} unexpected")

    reference_digests = {}
    references = {}
    if reference_root is not None:
        import numpy as np

    rows = []
    for key, (name, arm) in expected.items():
        row = json.loads(found[key].read_text())
        if (row["case"], row["arm"], row["seed"]) != (name, arm, seed):
            raise ValueError(f"{key}: case, configuration, or seed disagrees with manifest")
        case = cases[name]["case"]
        if (row["profile"], row["regime"]) != (case["profile"], case["regime"]):
            raise ValueError(f"{key}: profile or regime disagrees with manifest")
        digest = row["reference_sha256"]
        if name not in reference_digests and reference_root is not None:
            reference = reference_root / f"{name}.npz"
            reference_digests[name] = sha256(reference.read_bytes()).hexdigest()
            with np.load(reference) as arrays:
                references[name] = arrays["z"], arrays["field"], arrays["powers"]
        if digest != reference_digests.setdefault(name, digest):
            raise ValueError(f"{key}: reference checksum differs")
        if row["status"] == "ok":
            if not all(math.isfinite(row[metric]) and row[metric] >= 0 for metric in (
                "relative_field_l2", "error_R", "error_T", "error_A",
            )):
                raise ValueError(f"{key}: invalid error")
            prediction = found[key].with_suffix(".npz")
            if not prediction.is_file():
                raise ValueError(f"{key}: prediction archive missing")
            if reference_root is not None:
                z, field, powers = references[name]
                with np.load(prediction) as arrays:
                    predicted = arrays["field"]
                    if not np.array_equal(z, arrays["z"]) or predicted.shape != field.shape:
                        raise ValueError(f"{key}: prediction grid or shape disagrees with reference")
                    reflection, transmission = np.abs(arrays["amplitudes"].astype(complex)) ** 2
                if case["eps_in"] != case["eps_out"] or case["angle"] != 0:
                    raise ValueError(f"{key}: power check assumes equal exteriors and normal incidence")
                check = np.linalg.norm(predicted - field) / np.linalg.norm(field)
                power_errors = np.abs([reflection, transmission, 1 - reflection - transmission] - powers)
                if not math.isclose(check, row["relative_field_l2"], rel_tol=1e-10):
                    raise ValueError(f"{key}: field error disagrees with saved prediction")
                if not np.allclose(power_errors, [row["error_R"], row["error_T"], row["error_A"]],
                                   rtol=1e-10, atol=1e-14):
                    raise ValueError(f"{key}: power errors disagree with saved amplitudes")
        elif row["status"] != "failure" or not row.get("reason"):
            raise ValueError(f"{key}: invalid failure record")
        rows.append(row)
    return rows, arms


def calculate(rows, arms):
    groups = {"all": rows}
    for regime in sorted({row["regime"] for row in rows}):
        groups[regime] = [row for row in rows if row["regime"] == regime]

    def error(row):
        return row.get("relative_field_l2", math.inf)

    result = {}
    for group, items in groups.items():
        baseline = {row["case"]: error(row) for row in items if row["arm"] == "baseline"}
        baseline_median = median(baseline.values())
        result[group] = {}
        for arm in arms:
            selected = [row for row in items if row["arm"] == arm]
            errors = [error(row) for row in selected]
            metrics = [error(row) for row in selected if row["status"] == "ok"]
            central = median(errors)
            result[group][arm] = {
                "runs": len(selected),
                "failures": len(selected) - len(metrics),
                "median_relative_field_l2": central if math.isfinite(central) else None,
                "median_improvement": (
                    baseline_median / central
                    if 0 < central < math.inf and math.isfinite(baseline_median) else None
                ),
                "within_1pct": sum(value <= 0.01 for value in errors),
                "paired_wins": sum(error(row) < baseline[row["case"]] for row in selected),
                "median_training_s": (
                    median(row["train_s"] for row in selected if row["status"] == "ok")
                    if metrics else None
                ),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference-root", type=Path)
    args = parser.parse_args()
    rows, arms = load_results(args.root, args.reference_root)
    fields = sorted({key for row in rows for key in row})
    with (args.root / "runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "runs": len(rows),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "reference_files_checked": args.reference_root is not None,
        "results": calculate(rows, arms),
    }
    output = json.dumps(report, indent=2, allow_nan=False)
    (args.root / "verified-summary.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
