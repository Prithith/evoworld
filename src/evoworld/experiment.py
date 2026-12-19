"""Run many seeds of many conditions in parallel and record how to reproduce them.

An experiment is a set of named conditions (config overrides) run over a list of
seeds. Every run is independent and fully determined by its config and seed, so
the results do not depend on how many worker processes are used.
"""

import csv
import json
import math
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from evoworld.config import WorldConfig
from evoworld.rng import make_rng
from evoworld.world import World

Overrides = dict[str, int | float | str]
Row = dict[str, float | int | str]
_Job = tuple[str, Overrides, int, int, int]


@dataclass(frozen=True)
class Experiment:
    """Conditions x seeds. Metrics are measured over ticks > measure_from."""

    name: str
    conditions: dict[str, Overrides]
    seeds: tuple[int, ...]
    ticks: int
    measure_from: int


def run_job(job: _Job) -> Row:
    """Run one (condition, seed) simulation and summarise its measuring window."""
    label, overrides, seed, ticks, measure_from = job
    kwargs: dict[str, Any] = dict(overrides)
    world = World(replace(WorldConfig(seed=seed), **kwargs))
    population: list[int] = []
    vision: list[float] = []
    energy: list[float] = []
    for _ in range(ticks):
        world.step()
        if world.tick > measure_from:
            population.append(len(world.organisms))
            if world.organisms:
                stats = world.stats()
                vision.append(stats["mean_vision"])
                energy.append(stats["mean_energy"])
    return {
        "condition": label,
        "seed": seed,
        "extinct": int(not world.organisms),
        "final_population": len(world.organisms),
        "mean_population": mean(population) if population else math.nan,
        "mean_vision": mean(vision) if vision else math.nan,
        "mean_energy": mean(energy) if energy else math.nan,
    }


def _git_state() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    return commit, dirty


def run_experiment(
    experiment: Experiment, out_dir: Path, workers: int | None = None
) -> list[Row]:
    """Run every (condition, seed) pair and write results.csv + manifest.json.

    workers=1 runs serially; None uses one process per CPU core.
    """
    jobs: list[_Job] = [
        (label, overrides, seed, experiment.ticks, experiment.measure_from)
        for label, overrides in experiment.conditions.items()
        for seed in experiment.seeds
    ]
    if workers == 1:
        rows = [run_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(run_job, jobs))  # map keeps the job order

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    commit, dirty = _git_state()
    manifest = {
        "name": experiment.name,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": commit,
        "git_uncommitted_changes": dirty,
        "ticks": experiment.ticks,
        "measure_from": experiment.measure_from,
        "seeds": list(experiment.seeds),
        "conditions": experiment.conditions,
        "base_config": WorldConfig(seed=0).to_dict(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return rows


def bootstrap_ci(
    values: list[float],
    *,
    seed: int = 12345,
    resamples: int = 10_000,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean.

    Uses its own fixed seed, so the interval is reproducible.
    """
    if not values:
        raise ValueError("bootstrap_ci needs at least one value")
    rng = make_rng(seed)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(resamples))
    low = means[int((1 - confidence) / 2 * resamples)]
    high = means[int((1 + confidence) / 2 * resamples) - 1]
    return low, high


def summarize(
    rows: list[Row], metric: str, *, include_extinct: bool = False
) -> list[dict[str, float | int | str]]:
    """Per condition: runs, extinctions, and the metric's mean with a 95% CI.

    By default extinct runs are counted but not averaged into the metric (right
    for traits such as vision, which are undefined without a population). Use
    include_extinct=True for outcomes such as population size, where an extinct
    run is a genuine zero and leaving it out would hide the failures.
    """
    labels = list(dict.fromkeys(str(r["condition"]) for r in rows))
    summary: list[dict[str, float | int | str]] = []
    for label in labels:
        cell = [r for r in rows if r["condition"] == label]
        alive = [float(r[metric]) for r in cell if not r["extinct"]]
        used = [float(r[metric]) for r in cell if include_extinct or not r["extinct"]]
        entry: dict[str, float | int | str] = {
            "condition": label,
            "runs": len(cell),
            "extinct": len(cell) - len(alive),
            "alive": len(alive),
        }
        if used:
            low, high = bootstrap_ci(used)
            entry.update(mean=mean(used), ci_low=low, ci_high=high)
        else:
            entry.update(mean=math.nan, ci_low=math.nan, ci_high=math.nan)
        summary.append(entry)
    return summary


def paired_difference(
    rows: list[Row], a: str, b: str, metric: str
) -> tuple[float, float, float]:
    """Mean of (a - b) over seeds, with a 95% bootstrap CI.

    Conditions run on the same seeds face the same world (same patch positions),
    so pairing by seed removes the world-to-world variation.
    """
    value = {(str(r["condition"]), int(r["seed"])): float(r[metric]) for r in rows}
    seeds_a = {seed for (cond, seed) in value if cond == a}
    seeds_b = {seed for (cond, seed) in value if cond == b}
    diffs = [value[(a, s)] - value[(b, s)] for s in sorted(seeds_a & seeds_b)]
    low, high = bootstrap_ci(diffs)
    return mean(diffs), low, high
