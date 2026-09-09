"""Run or resume all six HelPINN comparisons with a pilot and a time limit."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
from time import monotonic

import numpy as np
import scipy
import torch

from scripts._experiment_cases import make_studies, read_cases
from scripts._experiment_job import evaluate, initialize, reference_path
from scripts._experiment_progress import eta, progress, timing_medians
from scripts.run_pinn_pipelines import dump, source_digest


def select_pilot(jobs):
    groups = {}
    for job in sorted(jobs, key=lambda item: item.id):
        if job.seed in (None, 37):
            by_case = groups.setdefault(job.timing_group, {})
            by_case.setdefault(job.name, job)
    return {job for by_case in groups.values() for job in list(by_case.values())[:2]}


def subset(studies, balanced, strategy):
    if strategy == "full":
        return studies
    return {key: {job for job in jobs if job.name in balanced
                  and (strategy != "seed37" or job.seed in (None, 37))}
            for key, jobs in studies.items()}


def configure(root, archive, critical_refs, jobs, cases, config):
    paths = {job.name: reference_path(archive, critical_refs, cases[job.name], job) for job in jobs}
    manifest = dict(config=config, code=source_digest(), host=platform.node(), device="cpu",
                    torch=str(torch.__version__), scipy=scipy.__version__, numpy=np.__version__,
                    archive_sha256=hashlib.sha256((archive / "manifest.json").read_bytes()).hexdigest(),
                    references={name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for name, path in sorted(paths.items())})
    path = root / "experiment-settings.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"{path} differs from the requested configuration or inputs")
    dump(path, manifest)
    return paths


def main(study=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("critical_refs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--limit-s", type=float, default=10800)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.limit_s <= 0:
        parser.error("Use positive worker counts and time limits")
    args.output = args.output.resolve()
    start = monotonic()
    config, cases, architecture, critical, balanced = read_cases(args.archive)
    all_studies = make_studies(config, architecture, critical)
    all_jobs = set.union(*all_studies.values())
    studies = all_studies if study is None else {study: all_studies[study]}
    jobs = set.union(*studies.values())
    (args.output / "jobs").mkdir(parents=True, exist_ok=True)
    paths = configure(args.output, args.archive, args.critical_refs, all_jobs, cases, config)
    records = {row["id"]: row for path in (args.output / "jobs").glob("*.json")
               for row in (json.loads(path.read_text()),)}
    strategies = ("full", "balanced", "seed37")
    strategy_index = 0

    def publish(stage, selected):
        update = progress(selected, records, args.workers, stage, strategies[strategy_index],
                          monotonic() - start)
        dump(args.output / "progress.json", update)
        print(json.dumps(update), flush=True)

    def run_batch(pool, batch):
        futures = [pool.submit(evaluate, args.output, config, job, cases[job.name], paths[job.name])
                   for job in batch]
        for future in as_completed(futures):
            row = future.result()
            records[row["id"]] = row

    pilot = select_pilot(jobs)
    publish("pilot-start", studies)
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = sorted((job for job in pilot if job.id not in records), key=lambda job: job.id)
        for offset in range(0, len(pending), args.workers):
            batch = pending[offset:offset + args.workers]
            if monotonic() - start >= args.limit_s:
                publish("time-limit", studies)
                return
            run_batch(pool, batch)
        publish("pilot-complete", studies)
        if args.pilot_only:
            return

        last_publish = monotonic()
        while True:
            strategy = strategies[strategy_index]
            selected = subset(studies, balanced, strategy)
            selected_jobs = set.union(*selected.values())
            pending = sorted((job for job in selected_jobs if job.id not in records),
                             key=lambda job: job.id)
            if not pending:
                publish("complete", selected)
                break
            elapsed = monotonic() - start
            timings = timing_medians(records)
            remaining = eta(selected_jobs, records, timings, args.workers)
            if elapsed + remaining > args.limit_s and strategy_index < len(strategies) - 1:
                strategy_index += 1
                publish("strategy-change", subset(studies, balanced, strategies[strategy_index]))
                continue
            if elapsed + max(timings[job.timing_group] for job in pending[:args.workers]) >= args.limit_s:
                publish("time-limit", selected)
                break
            run_batch(pool, pending[:args.workers])
            if monotonic() - last_publish >= 10:
                publish("running", selected)
                last_publish = monotonic()


if __name__ == "__main__":
    main()
