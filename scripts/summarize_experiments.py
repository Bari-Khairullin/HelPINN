"""Summarize paired comparisons, retaining failures in denominators."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from scripts._experiment_cases import ARCHITECTURE, make_studies, read_cases
from scripts.run_pinn_pipelines import dump


def statistics(rows):
    successful = [row for row in rows if row["status"] == "ok"]
    stats = dict(recorded=len(rows), failed=len(rows) - len(successful),
                 within_1pct=sum(row.get("passes_1pct", False) for row in rows))
    for key in ("relative_field_l2", "error_R", "error_T", "error_A",
                "optimization_s", "reconstruction_s", "min_weight"):
        values = [row[key] for row in successful if key in row]
        if values:
            stats[f"median_{key}"] = float(np.median(values))
            stats[f"p90_{key}"] = float(np.quantile(values, 0.9))
    return stats


def report(args):
    config, _, architecture, critical, _ = read_cases(args.archive)
    studies = make_studies(config, architecture, critical)
    rows = {row["id"]: row for path in (args.output / "jobs").glob("*.json")
            for row in (json.loads(path.read_text()),)}
    summary = []
    for study, jobs in studies.items():
        groups = defaultdict(lambda: defaultdict(list))
        for job in sorted(jobs, key=lambda j: j.id):
            groups[job.method, job.critical][job.variant].append(job)
        for (method, is_critical), variants in sorted(groups.items()):
            control = "baseline" if study in ARCHITECTURE else "uniform"
            treatment = next(name for name in variants if name != control)
            expected = {name: len(members) for name, members in variants.items()}
            arms = {name: [rows[job.id] for job in members if job.id in rows]
                    for name, members in variants.items()}
            key = lambda row: (row["name"], row["seed"])
            controls = {key(row): row for row in arms[control]}
            treated = {key(row): row for row in arms[treatment]}
            paired = sorted(controls.keys() & treated.keys())
            deltas = [treated[k]["relative_field_l2"] - controls[k]["relative_field_l2"]
                      for k in paired if controls[k]["status"] == treated[k]["status"] == "ok"]
            entry = dict(study=study, method=method, critical=is_critical,
                         control=control, treatment=treatment, expected=expected[control],
                         pairs=len(paired), finite_pairs=len(deltas),
                         better=sum(value < 0 for value in deltas),
                         worse=sum(value > 0 for value in deltas),
                         median_delta_l2=float(np.median(deltas)) if deltas else None,
                         control_metrics=statistics(arms[control]),
                         treatment_metrics=statistics(arms[treatment]))
            if args.prior and study in ARCHITECTURE:
                diffs = []
                for row in arms[control] + arms[treatment]:
                    archived = args.prior / f"{row['id']}.json"
                    if archived.exists() and row["status"] == "ok":
                        old = json.loads(archived.read_text())
                        if old["status"] == "ok":
                            diffs.append(abs(row["relative_field_l2"] - old["relative_field_l2"]))
                entry.update(archive_matched=len(diffs),
                             archive_median_abs_delta_l2=float(np.median(diffs)) if diffs else None,
                             archive_max_abs_delta_l2=max(diffs, default=None))
            summary.append(entry)
    dump(args.output / "summary.json", summary)
    keys = sorted({key for row in rows.values() for key in row})
    with (args.output / "runs.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows[name] for name in sorted(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior", type=Path)
    report(parser.parse_args())


if __name__ == "__main__":
    main()
