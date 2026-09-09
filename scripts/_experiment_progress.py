"""Report completed checkpoints and estimate remaining wall-clock time."""

from collections import defaultdict
from statistics import median


def timing_medians(records):
    groups = defaultdict(list)
    for row in records.values():
        key = row["method"], row["variant"], row["critical"]
        groups[key].append(row["elapsed_s"])
    return {key: median(times) for key, times in groups.items()}


def eta(jobs, records, timings, workers):
    remaining = [timings[job.timing_group] for job in jobs if job.id not in records]
    return max(sum(remaining) / workers, max(remaining, default=0.0))


def progress(studies, records, workers, stage, plan, elapsed):
    jobs = set.union(*studies.values())
    done = [records[job.id] for job in jobs if job.id in records]
    timings = timing_medians(records)
    remaining = any(job.id not in records and job.timing_group not in timings for job in jobs)
    by_study = {}
    for key, selected in studies.items():
        by_study[key] = dict(
            done=sum(job.id in records for job in selected), total=len(selected),
            failures=sum(job.id in records and records[job.id]["status"] != "ok" for job in selected),
            eta_s=None if remaining else round(eta(selected, records, timings, workers), 1),
        )
    return dict(stage=stage, plan=plan, done=len(done), total=len(jobs),
                failures=sum(row["status"] != "ok" for row in done),
                elapsed_s=round(elapsed, 1),
                eta_s=None if remaining else round(eta(jobs, records, timings, workers), 1),
                studies=by_study,
                pilot_median_job_s={"/".join(map(str, key)): round(value, 3)
                                    for key, value in timings.items()})
