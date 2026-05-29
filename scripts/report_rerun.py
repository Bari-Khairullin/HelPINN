"""Generate Benchmark tables and appendix figures from completed jobs."""

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


GAPS = ("collocation_gap", "quadrature_gap", "reference_gap", "evaluation_gap")
METRICS = ("relative_field_l2", "error_R", "error_T", "error_A")


def csv_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)



def audit_global_coordinates(row, config):
    """Measure gaps after the float32 conversion and reversed-coordinate transform."""
    length = row["left"] + row["thickness"] + row["right"]
    edges = np.linspace(0, length, config["collocation"] + 1)
    x = np.r_[0, (edges[:-1] + edges[1:]) / 2, length].astype(np.float32)
    count = max(513, int(128 * length / row["wavelength"]) + 1)
    z = np.linspace(0, length, count).astype(np.float32)
    row["evaluation_gap"] = max(row["evaluation_gap"], float(np.diff(z).max()))
    if row["method"] == "lie":
        x = x[-1] - x[::-1]
        row["quadrature_gap"] = float(np.diff(z[-1] - z[::-1]).max())
    row["collocation_gap"] = float(np.diff(x).max())



def describe(values):
    return dict(zip(("median", "p90", "max"), np.percentile(values, [50, 90, 100])))


def summarize(rows, group_keys):
    key = lambda row: tuple(row[k] for k in group_keys)
    for group, records in groupby(sorted(rows, key=key), key=key):
        group_rows = list(records)
        valid = [row for row in group_rows if row["status"] == "ok"]
        stats = dict(zip(group_keys, group))
        passed = sum(row["passes_1pct"] for row in valid)
        stats.update(total=len(group_rows), valid=len(valid), passed=passed,
                     fraction_passed=passed / len(group_rows))
        for metric in METRICS:
            if valid:
                stats.update({f"{metric}_{stat}": value for stat, value in
                              describe([row[metric] for row in valid]).items()})
        for metric in GAPS:
            values = [row[metric] / row["wavelength"] for row in group_rows if metric in row]
            if values:
                stats[metric] = max(values)
        yield stats


def figures(root, rows, ablations):
    def save(fig, name):
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(root / "figures" / f"{name}.{suffix}", dpi=180)
        plt.close(fig)

    valid = [row for row in rows if row["status"] == "ok"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, label in (("direct", "Прямой PINN"), ("lie", "Глобальный Lie/Riccati"),
                          ("local", "Локальный Lie/Riccati")):
        errors = sorted(max(row["relative_field_l2"] * 100, 1e-14)
                        for row in valid if row["series"] == "benchmark" and row["method"] == method
                        and row.get("variant", "baseline") == "baseline")
        if errors:
            ax.step(errors, np.arange(1, len(errors) + 1) / len(errors), label=label, where="post")
    ax.axvline(1, linestyle="--", color="0.5")
    ax.set(xscale="log", xlabel="Относительная ошибка комплексного поля, %", ylabel="Доля прогонов")
    ax.legend()
    save(fig, "field-distribution")

    examples = [row for row in valid if row["series"] == "critical" and row["profile"] == "slab"
                and row["density"] in (0.99, 1.01) and row["collision"] == 0 and row["thickness"] == 6]
    if len(examples) == 2:
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
        for col, row in enumerate(sorted(examples, key=lambda row: row["density"])):
            with np.load(root / "jobs" / (row["id"] + ".npz")) as pred, np.load(row["reference"]) as ref:
                z, field, target = pred["z"], pred["field"], ref["field"]
                for values, label in ((target, "PlasmaTorch"), (field, "Локальный PINN")):
                    axes[0, col].plot(z, values.real, label=label)
                    axes[0, col].plot(z, values.imag, linestyle="--", color=axes[0, col].lines[-1].get_color())
                axes[0, col].set_title(f"nₑ/nкр = {row['density']:.2f}")
                axes[1, col].plot(z, abs(field - target))
                axes[1, col].set_xlabel("z / λ₀")
        axes[0, 0].set_ylabel("Re E (—), Im E (– –)")
        axes[1, 0].set_ylabel("|E − Eэт|")
        axes[0, 0].legend()
        save(fig, "critical-fields")

    if ablations:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for (width, cells), group in groupby(
            sorted(ablations, key=lambda row: (row["width"], row["cells"])),
            key=lambda row: (row["width"], row["cells"])
        ):
            records = [row for row in group if row["valid_repeats"] == 3]
            if not records:
                continue
            label = f"{width} / {cells}"
            axes[0].scatter([label] * len(records), [row["relative_field_l2"] * 100 for row in records], s=10)
            opt, rec = (np.median([row[k] for row in records])
                        for k in ("optimization_s", "reconstruction_s"))
            axes[1].bar(label, opt, color="tab:blue")
            axes[1].bar(label, rec, bottom=opt, color="tab:orange")
        axes[0].set_ylim(bottom=0)
        axes[0].set_ylabel("Ошибка поля, %")
        axes[1].set_ylabel("Медианное время, с")
        axes[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=color, label=label)
                                for color, label in (("tab:blue", "Оптимизация"),
                                                     ("tab:orange", "Восстановление"))])
        for ax in axes:
            ax.set_xlabel("Ширина / поддомены на λ₀")
        save(fig, "local-ablation")



def report(root, summary, baseline, case_counts, critical, ablations, missing):
    lines = ["# Повторный прогон HelPINN", ""]
    if missing:
        lines.extend([f"Промежуточный срез. Ожидается ещё {len(missing)} прогонов.", ""])
    lines.extend([
        "## 1.3. Постановка и выполненные расчёты", "",
        "Повторный бенчмарк включает 256 исходных задач. После пилота из 12 задач "
        "выполняется полный набор из 2 112 прогонов прямого и глобального Lie/Riccati PINN "
        "и 256 прогонов локального Lie/Riccati PINN. Сохранены исходные постановки, "
        "seed 17, 37 и 71 и настройки оптимизации. Использованы архивные решения PlasmaTorch "
        "с послойным представлением слоя и ступеньки и с аппроксимацией гладких профилей "
        "постоянными значениями в серединах ячеек.", "",
        r"Околокритическая серия охватывает 120 задач при нормальном падении TE. "
        r"Рассмотрены слой, ступенька, линейный и экспоненциальный профили при "
        r"$n_e/n_{\mathrm{кр}}=0{,}95; 0{,}99; 1; 1{,}01; 1{,}05$, "
        r"нормированной частоте столкновений $0; 10^{-4}; 10^{-2}$ "
        r"и толщине $3\lambda_0$ или $6\lambda_0$. Для каждой постановки PlasmaTorch "
        r"рассчитан один раз при 128 интервалах на $\lambda_0$. При нулевой "
        r"проницаемости использован физический базис PlasmaTorch, в котором поле "
        r"внутри однородной ячейки линейно.", "",
        r"На 24 исходных задачах абляций сопоставлены пять пар «ширина сети, поддомены на $\lambda_0$» "
        "(10, 4), (6, 4), (14, 4), (10, 2), (10, 8). На каждую пару и задачу приходится "
        "три последовательных однопоточных запуска на одном CPU. Время оптимизации и "
        "восстановления поля измерено раздельно. PINN обучены по уравнению и граничным "
        "условиям. Эталонные поля использованы при оценке.", "",
    ])
    if missing:
        lines = [line.replace("рассчитан один раз", "рассчитывается один раз")
                 .replace("сопоставлены пять пар", "предусмотрено сравнение пяти пар")
                 .replace("измерено раздельно", "измеряется раздельно")
                 for line in lines]
    lines.extend([
        r"Максимальный фактический шаг в долях $\lambda_0$. Требуемый предел 0,125.", "",
        "| Серия | Метод | Коллокация | Квадратура | Эталон | Оценка поля |",
        "|---|---|---:|---:|---:|---:|",
    ])
    labels = {"benchmark": "Исходный бенчмарк", "critical": "Околокритическая серия",
              "ablation": "Абляции", "direct": "Прямой PINN", "lie": "Глобальный Lie/Riccati",
              "local": "Локальный Lie/Riccati"}
    for row in summary:
        gaps = [f"{row[key]:.6f}" if key in row else "—" for key in GAPS]
        lines.append("| " + " | ".join([labels[row["series"]], labels[row["method"]], *gaps]) + " |")
    lines.extend(["", "## 1.4. Точность и затраты времени", "",
                  "Ошибки поля приведены в процентах. Для коэффициентов указаны абсолютные ошибки.",
                  "Доли рассчитаны от всех зафиксированных прогонов, включая сбои. "
                  "Статистики ошибок рассчитаны по прогонам с конечным результатом.", "",
                  "| Серия | Метод | ≤1% | Медиана / P90 / максимум поля, % | "
                  "Медиана / P90 / максимум R | T | A |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    baseline = [dict(row, series="Базовые настройки") for row in baseline if row["method"] != "local"]
    for row in [*summary, *baseline]:
        values = [" / ".join(
            f"{row[f'{metric}_{stat}'] * (100 if metric == METRICS[0] else 1):.4g}"
            for stat in ("median", "p90", "max")) if f"{metric}_median" in row else "—"
            for metric in METRICS]
        lines.append("| " + " | ".join([labels.get(row["series"], row["series"]), labels[row["method"]],
                     f"{row['passed']}/{row['total']} ({row['fraction_passed']:.1%})", *values]) + " |")
    lines.extend(["", "Доля исходных задач, на которых каждый завершённый набор базовых "
                  "seed уложился в 1%. Сбой считается превышением.", "",
                  "| Метод | Задачи с ошибкой ≤1% |", "|---|---:|"])
    for row in case_counts:
        lines.append(f"| {labels[row['method']]} | {row['passed']}/{row['total']} |")
    if critical:
        lines.extend(["", "Доля задач с ошибкой поля ≤1% по условиям околокритической серии.", "",
                      "| Параметр | Значение | ≤1% |", "|---|---|---:|"])
        condition_names = {"profile": "Профиль", "density": "Пиковая плотность",
                           "collision": "Частота столкновений", "thickness": "Толщина, λ₀"}
        profiles = {"slab": "Слой", "step": "Ступенька", "linear": "Линейный",
                    "exponential": "Экспоненциальный"}
        for key, name in condition_names.items():
            for row in summarize(critical, (key,)):
                lines.append(f"| {name} | {profiles.get(row[key], row[key])} | {row['passed']}/{row['total']} |")
    if ablations:
        lines.extend(["", "Медианы по задачам. Для времени на каждой задаче предварительно "
                      "взята медиана трёх запусков.", "",
                      "| Ширина | Поддомены на λ₀ | Задачи | Ошибка поля, % | Оптимизация, с | Восстановление, с |",
                      "|---:|---:|---:|---:|---:|---:|"])
        for width, cells in ((10, 4), (6, 4), (14, 4), (10, 2), (10, 8)):
            records = [row for row in ablations if (row["width"], row["cells"]) == (width, cells)
                       and row["valid_repeats"] == 3]
            if records:
                field, opt, rec = (np.median([row[k] for row in records])
                                   for k in (METRICS[0], "optimization_s", "reconstruction_s"))
                lines.append(f"| {width} | {cells} | {len(records)} | {100*field:.4g} | {opt:.4g} | {rec:.4g} |")
    lines.extend(["", "[Все прогоны](runs.csv) и "
                  "[таблица сбоев и превышений порога](failures-and-exceedances.csv).", "",
                  "## 1.6. Иллюстрации", ""])
    for filename, caption in (
        ("field-distribution", "Распределение ошибок трёх PINN при базовых настройках"),
        ("critical-fields", "Комплексное поле и поточечная ошибка при плотностях 0,99 и 1,01 от критической"),
        ("local-ablation", "Точность и время для пяти конфигураций локального PINN"),
    ):
        if (root / "figures" / f"{filename}.pdf").exists():
            lines.append(f"- [{caption}](figures/{filename}.pdf)")
    (root / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    rows, missing = [], []
    for job in manifest["jobs"]:
        path = root / "jobs" / (job["id"] + ".json")
        if path.exists():
            row = json.loads(path.read_text())
            if row["method"] in ("direct", "lie") and "evaluation_gap" in row:
                audit_global_coordinates(row, manifest["config"])
            if any(row.get(key, 0) > row["wavelength"] / 8 + 1e-12 for key in GAPS):
                row.update(status="failure", passes_1pct=False, reason="Grid gap exceeds lambda/8")
            rows.append(row)
        else:
            missing.append(job)
    if missing and not args.partial:
        parser.error(f"{len(missing)} runs are pending")
    (root / "figures").mkdir(exist_ok=True)
    csv_table(root / "runs.csv", rows)
    csv_table(root / "pending.csv", missing)
    csv_table(root / "failures-and-exceedances.csv",
              [row for row in rows if not row.get("passes_1pct")])
    summary = list(summarize(rows, ("series", "method")))
    csv_table(root / "summary.csv", summary)
    base = [row for row in rows if row["series"] == "benchmark"
            and row.get("variant", "baseline") == "baseline"]
    baseline = list(summarize(base, ("method",)))
    csv_table(root / "benchmark-baseline.csv", baseline)
    case_counts = []
    for method in ("direct", "lie", "local"):
        groups = [list(records) for _, records in groupby(
            sorted((row for row in base if row["method"] == method), key=lambda row: row["case"]),
            key=lambda row: row["case"])]
        complete = [group for group in groups if len(group) ==
                    (1 if method == "local" else len(manifest["config"]["seeds"]))]
        case_counts.append(dict(method=method, total=len(complete),
                                passed=sum(all(row.get("passes_1pct") for row in group)
                                           for group in complete)))
    csv_table(root / "benchmark-case-pass.csv", case_counts)
    critical = [row for row in rows if row["series"] == "critical"]
    csv_table(root / "critical-conditions.csv", [
        stat for key in ("profile", "density", "collision", "thickness")
        for stat in summarize(critical, (key,))
    ])
    ablations = []
    key = lambda row: (row["case"], row["width"], row["cells"])
    for group, records in groupby(sorted([row for row in rows if row["series"] == "ablation"],
                                        key=key), key=key):
        valid = [row for row in records if row["status"] == "ok"]
        result = dict(zip(("case", "width", "cells"), group), valid_repeats=len(valid))
        if valid:
            for metric in (*METRICS, "optimization_s", "reconstruction_s"):
                result[metric] = float(np.median([row[metric] for row in valid]))
        ablations.append(result)
    csv_table(root / "ablation-medians.csv", ablations)
    figures(root, rows, ablations)
    report(root, summary, baseline, case_counts, critical, ablations, missing)
    print(f"{len(rows)} recorded, {len(missing)} pending")


if __name__ == "__main__":
    main()
