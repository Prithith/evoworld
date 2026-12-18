"""EvoWorld experiment 2: when is a mind worth its cost?

Food grows only in a few patches, and the patches may jump to new places every
`change_interval` ticks. Three kinds of organism face the same worlds (same seed,
same patch positions):
  reactive - wanders when it sees no food
  memory   - goes back to food sites it remembers (a few slots, FIFO)
  learner  - learns which region of the grid pays best, from reward
  learner2 - the same, redesigned (docs/preregistration_learner2.md)
Vision is fixed and does not evolve, so differences come from the mind.

Metric: mean population over the last 1000 ticks, with extinct runs counted as
zero. Population is what the food supply sustains, so it is the fitness proxy.

Usage: python scripts/mind_experiment.py --part change|cost|learning [--seeds 20]
Output: outputs/mind_<part>/results.csv, manifest.json, summary.png
"""

import argparse
import os
from pathlib import Path

from evoworld.experiment import Experiment, Row, run_experiment, summarize

ENV = {
    "patch_count": 4,
    "patch_size": 5,
    "regrowth_rate": 0.3,
    "vision_radius": 2,
    "mutation_rate": 0.0,
}
MINDS = ["reactive", "memory", "learner", "learner2"]
INTERVALS = [0, 400, 200, 100]  # 0 = patches never move
MEMORY_COSTS = [0.0, 0.005, 0.01, 0.02]  # energy per memory slot per tick (5 slots)
LEARNING_COSTS = [0.0, 0.025, 0.05, 0.1]  # energy per tick for learner2
TICKS = 3000
MEASURE_FROM = 2000


def build_change(seeds: int) -> Experiment:
    conditions = {
        f"{mind},every={interval}": {**ENV, "mind": mind, "change_interval": interval}
        for interval in INTERVALS
        for mind in MINDS
    }
    return Experiment(
        "mind_change", conditions, tuple(range(1, seeds + 1)), TICKS, MEASURE_FROM
    )


def build_cost(seeds: int) -> Experiment:
    conditions = {}
    for interval in (0, 400):
        conditions[f"reactive,every={interval}"] = {
            **ENV,
            "mind": "reactive",
            "change_interval": interval,
        }
        for cost in MEMORY_COSTS:
            conditions[f"memory cost={cost},every={interval}"] = {
                **ENV,
                "mind": "memory",
                "memory_cost": cost,
                "change_interval": interval,
            }
    return Experiment(
        "mind_cost", conditions, tuple(range(1, seeds + 1)), TICKS, MEASURE_FROM
    )


def build_learning_cost(seeds: int) -> Experiment:
    interval = 100
    conditions = {
        f"reactive,every={interval}": {
            **ENV,
            "mind": "reactive",
            "change_interval": interval,
        }
    }
    for cost in LEARNING_COSTS:
        conditions[f"learner2 cost={cost},every={interval}"] = {
            **ENV,
            "mind": "learner2",
            "learning_cost": cost,
            "change_interval": interval,
        }
    return Experiment(
        "mind_learning_cost",
        conditions,
        tuple(range(1, seeds + 1)),
        TICKS,
        MEASURE_FROM,
    )


def print_table(rows: list[Row], seeds: int) -> None:
    print(f"\n{seeds} seeds per condition; mean population (extinct runs = 0), 95% CI")
    print(f"{'condition':<28} {'extinct':>8} {'mean pop':>9} {'95% CI':>16}")
    for e in summarize(rows, "mean_population", include_extinct=True):
        extinct = f"{e['extinct']}/{e['runs']}"
        ci = f"[{float(e['ci_low']):.1f}, {float(e['ci_high']):.1f}]"
        print(f"{e['condition']:<28} {extinct:>8} {float(e['mean']):>9.1f} {ci:>16}")


def plot(rows: list[Row], part: str, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the plot (pip install matplotlib)")
        return
    summary = {
        str(e["condition"]): e
        for e in summarize(rows, "mean_population", include_extinct=True)
    }
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if part == "change":
        labels = ["static" if i == 0 else f"every {i}" for i in INTERVALS]
        for mind in MINDS:
            entries = [summary[f"{mind},every={i}"] for i in INTERVALS]
            means = [float(e["mean"]) for e in entries]
            lo = [m - float(e["ci_low"]) for m, e in zip(means, entries, strict=True)]
            hi = [float(e["ci_high"]) - m for m, e in zip(means, entries, strict=True)]
            ax.errorbar(labels, means, yerr=[lo, hi], marker="o", capsize=4, label=mind)
        ax.set_xlabel("how often the food patches jump (ticks)")
        ax.set_title("Population by mind and environment change rate")
    elif part == "learning":
        entries = [summary[f"learner2 cost={c},every=100"] for c in LEARNING_COSTS]
        means = [float(e["mean"]) for e in entries]
        lo = [m - float(e["ci_low"]) for m, e in zip(means, entries, strict=True)]
        hi = [float(e["ci_high"]) - m for m, e in zip(means, entries, strict=True)]
        line = ax.errorbar(
            LEARNING_COSTS,
            means,
            yerr=[lo, hi],
            marker="o",
            capsize=4,
            label="learner2, patches jump every 100",
        )
        ax.axhline(
            float(summary["reactive,every=100"]["mean"]),
            ls="--",
            color=line[0].get_color(),
            alpha=0.6,
            label="reactive (no mind cost)",
        )
        ax.set_xlabel("learning cost per tick")
        ax.set_title("Where learning stops paying: population vs learning cost")
    else:
        for interval in (0, 400):
            name = "static" if interval == 0 else f"every {interval}"
            entries = [
                summary[f"memory cost={c},every={interval}"] for c in MEMORY_COSTS
            ]
            means = [float(e["mean"]) for e in entries]
            lo = [m - float(e["ci_low"]) for m, e in zip(means, entries, strict=True)]
            hi = [float(e["ci_high"]) - m for m, e in zip(means, entries, strict=True)]
            line = ax.errorbar(
                MEMORY_COSTS,
                means,
                yerr=[lo, hi],
                marker="o",
                capsize=4,
                label=f"memory, patches {name}",
            )
            base = float(summary[f"reactive,every={interval}"]["mean"])
            ax.axhline(
                base,
                ls="--",
                color=line[0].get_color(),
                alpha=0.6,
                label=f"reactive, patches {name}",
            )
        ax.set_xlabel("memory cost per slot per tick (5 slots)")
        ax.set_title("Where memory stops paying: population vs memory cost")
    ax.set_ylabel("mean population (95% bootstrap CI)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["change", "cost", "learning"], required=True)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    builders = {
        "change": build_change,
        "cost": build_cost,
        "learning": build_learning_cost,
    }
    experiment = builders[args.part](args.seeds)
    out_dir = Path("outputs") / experiment.name
    rows = run_experiment(experiment, out_dir, workers=args.workers)
    print_table(rows, args.seeds)
    plot(rows, args.part, out_dir / "summary.png")


if __name__ == "__main__":
    main()
