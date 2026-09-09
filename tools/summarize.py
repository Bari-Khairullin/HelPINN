"""Build report-ready tables and figures from a benchmark output directory."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METRICS = (
    "relative_field_l2", "error_R", "error_T", "error_A",
)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(
            key for row in rows for key in row
        )))
        writer.writeheader()
        writer.writerows(rows)


def reevaluate(root, data, reference_dir):
    case = data["case"]
    path = reference_dir / f"{case}.json"
    if not path.exists():
        return
    reference = json.loads(path.read_text())
    data["reference"] = reference
    for metric in ("relative_field_l2", "error_R", "error_T", "error_A"):
        data.pop(metric, None)
    if reference["status"] != "ok":
        return
    with (
        np.load(root / "jobs" / f"{data['id']}.npz") as predicted,
        np.load(path.with_suffix(".npz")) as expected,
    ):
        difference = predicted["field"] - expected["field"]
        data["relative_field_l2"] = float(np.linalg.norm(difference) / np.linalg.norm(expected["field"]))
        errors = np.abs(predicted["powers"] - expected["powers"])
        data.update(zip(("error_R", "error_T", "error_A"), errors.tolist()))


def read_runs(root):
    manifest = json.loads((root / "manifest.json").read_text())
    runs = []
    for job in manifest["jobs"]:
        path = root / "jobs" / f"{job['id']}.json"
        data = json.loads(path.read_text()) if path.exists() else {"status": "pending"}
        if data["status"] == "ok":
            reevaluate(root, data, root / "reference-midpoint")
        reference = data.pop("reference", {})
        case = manifest["cases"][job["case"]]
        runs.append({
            **job, "profile": case["profile"], "regime": case["regime"], **data,
            "reference_status": reference.get("status", "pending"),
            "reference_s": reference.get("reference_s"),
            "reference_discretization": reference.get("discretization", "native"),
        })
    return runs


def aggregate(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[run["profile"], run["regime"], run["method"], run["variant"]].append(run)
    output = []
    for (profile, regime, method, variant), group in sorted(groups.items()):
        complete = [row for row in group if row["status"] != "pending"]
        comparable = [row for row in group if "relative_field_l2" in row]
        record = {
            "profile": profile, "regime": regime, "method": method, "variant": variant,
            "planned": len(group), "complete": len(complete),
            "finite": sum(row["status"] == "ok" for row in group),
            "comparable": len(comparable),
            "within_10pct_field_l2": sum(row["relative_field_l2"] <= 0.1 for row in comparable),
        }
        for metric in METRICS:
            values = [row[metric] for row in group if row.get(metric) is not None]
            record[f"{metric}_median"] = float(np.median(values)) if values else None
            record[f"{metric}_p90"] = float(np.quantile(values, 0.9)) if values else None
        output.append(record)
    return output


def timings(runs):
    groups = defaultdict(list)
    for row in runs:
        if row["status"] == "ok":
            groups[row["method"], row["variant"], row["device"]].append(row)
    result = []
    for (method, variant, device), group in sorted(groups.items()):
        result.append({
            "method": method, "variant": variant, "device": device,
            "count": len(group),
            "training_s_median": float(np.median([row["training_s"] for row in group])),
            "prediction_s_median": float(np.median([row["prediction_s"] for row in group])),
        })
    return result


def paired(runs):
    baseline = {(row["case"], row["method"], row["seed"]): row for row in runs
                if row["variant"] == "baseline" and "relative_field_l2" in row}
    deltas = []
    for row in runs:
        base = baseline.get((row["case"], row["method"], row["seed"]))
        if row["variant"] != "baseline" and base and "relative_field_l2" in row:
            deltas.append({
                "case": row["case"], "method": row["method"], "variant": row["variant"],
                "seed": row["seed"], "baseline_l2": base["relative_field_l2"],
                "variant_l2": row["relative_field_l2"],
                "delta_l2": row["relative_field_l2"] - base["relative_field_l2"],
            })
    return deltas


def write_overview(path, runs, deltas):
    comparable = [row for row in runs if "relative_field_l2" in row]
    lines = [
        "# HelPINN benchmark",
        "",
        f"- Terminal runs: {sum(row['status'] != 'pending' for row in runs)}/{len(runs)}.",
        f"- Finite outputs: {sum(row['status'] == 'ok' for row in runs)}.",
        f"- Runs with grid-checked PlasmaTorch comparisons: {len(comparable)}.",
        "- The 10% field-error threshold is a descriptive benchmark cutoff.",
        "",
        "| Baseline method | Compared | Median field L2 | P90 field L2 | L2 ≤ 0.1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in ("direct", "lie"):
        values = [row["relative_field_l2"] for row in comparable
                  if row["method"] == method and row["variant"] == "baseline"]
        if values:
            lines.append(
                f"| {method} | {len(values)} | {np.median(values):.4f} | "
                f"{np.quantile(values, 0.9):.4f} | {sum(value <= 0.1 for value in values)} |"
            )
    lines.extend([
        "", "| Method | Variant | Paired runs | Median change in field L2 | Improved runs |",
        "|---|---|---:|---:|---:|",
    ])
    for method, variant in sorted({(row["method"], row["variant"]) for row in deltas}):
        values = [row["delta_l2"] for row in deltas
                  if (row["method"], row["variant"]) == (method, variant)]
        lines.append(
            f"| {method} | {variant} | {len(values)} | "
            f"{np.median(values):+.4f} | {sum(value < 0 for value in values)} |"
        )
    path.write_text("\n".join(lines) + "\n")


def plot_ablations(deltas, output):
    if not deltas:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for axis, method in zip(axes, ("direct", "lie")):
        labels = sorted({row["variant"] for row in deltas if row["method"] == method})
        values = [[row["delta_l2"] for row in deltas
                   if row["method"] == method and row["variant"] == label] for label in labels]
        if values:
            axis.boxplot(values, tick_labels=labels, showfliers=False)
        axis.axhline(0, color="0.5")
        axis.tick_params(axis="x", labelrotation=25)
        axis.set_title(method)
    axes[0].set_ylabel("Change in relative field L2")
    fig.savefig(output / "ablations.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_fields(root, runs, output):
    profiles = ("slab", "linear", "step", "exponential")
    fig, axes = plt.subplots(2, 2, figsize=(9, 5))
    for profile, axis in zip(profiles, axes.flat):
        candidates = sorted((row for row in runs if row["method"] == "direct"
                             and row["profile"] == profile and row["regime"] == "near"
                             and row["variant"] == "baseline" and "relative_field_l2" in row),
                            key=lambda row: row["relative_field_l2"])
        if not candidates:
            axis.set_visible(False)
            continue
        selected = candidates[len(candidates) // 2]
        case = selected["case"]
        folder = "reference" if selected["reference_discretization"] == "native" else "reference-midpoint"
        with np.load(root / folder / f"{case}.npz") as reference:
            axis.plot(reference["z"], abs(reference["field"]), label="PlasmaTorch")
        for method in ("direct", "lie"):
            filename = f"{case}--{method}--baseline--{selected['seed']}.npz"
            path = root / "jobs" / filename
            if path.exists():
                with np.load(path) as predicted:
                    axis.plot(predicted["z"], abs(predicted["field"]), "--", label=method)
        axis.set(xlabel="z / wavelength", ylabel="Field magnitude", title=case)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "near-critical.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    runs = read_runs(args.root)
    if args.require_complete and any(row["status"] == "pending" for row in runs):
        parser.error("benchmark still has pending jobs")
    output = args.root / "report"
    output.mkdir(exist_ok=True)
    write_csv(output / "runs.csv", runs)
    write_csv(output / "summary.csv", aggregate(runs))
    write_csv(output / "timings.csv", timings(runs))
    deltas = paired(runs)
    write_csv(output / "ablations.csv", deltas)
    write_overview(output / "overview.md", runs, deltas)
    plot_ablations(deltas, output)
    plot_fields(args.root, runs, output)
    print(f"{sum(row['status'] != 'pending' for row in runs)}/{len(runs)} terminal jobs")
    print(f"{sum('relative_field_l2' in row for row in runs)} comparable runs")


if __name__ == "__main__":
    main()
