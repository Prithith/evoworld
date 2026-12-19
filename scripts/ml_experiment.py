"""EvoWorld experiment 3: neuroevolution and Q-learning.

Pre-registered in docs/preregistration_ml_minds.md.

compare: reactive, memory, learner2, qlearner and neural (4 hidden neurons) in a static
         world and in a volatile one (patches jump every 400 ticks after a warm-up).
size:    neural networks of 0/2/4/8 hidden neurons with a per-neuron energy cost.

Metric: mean population over the last 1000 ticks, extinct runs counted as zero.

Usage: python scripts/ml_experiment.py --part compare|size [--seeds 20]
Output: outputs/ml_<part>/results.csv, manifest.json, summary.png
"""

import argparse
import os
from pathlib import Path

from evoworld.experiment import (
    Experiment,
    Row,
    paired_difference,
    run_experiment,
    summarize,
)

ENV = {
    "patch_count": 4,
    "patch_size": 5,
    "regrowth_rate": 0.3,
    "vision_radius": 2,
    "mutation_rate": 0.0,
    "food_threshold": 0.3,
}
MINDS = ["reactive", "memory", "learner2", "qlearner", "neural"]
WORLDS = {
    "static": {"change_interval": 0},
    "volatile": {"change_interval": 400, "change_start": 4000},
}
HIDDEN = [0, 2, 4, 8]
NEURON_COSTS = [0.0, 0.02, 0.05]
TICKS = 8000
MEASURE_FROM = 7000


def build_compare(seeds: int, ticks: int, measure_from: int) -> Experiment:
    conditions = {
        f"{mind},{world}": {**ENV, **extra, "mind": mind, "hidden_neurons": 4}
        for world, extra in WORLDS.items()
        for mind in MINDS
    }
    return Experiment(
        "ml_compare", conditions, tuple(range(1, seeds + 1)), ticks, measure_from
    )


def build_size(seeds: int, ticks: int, measure_from: int) -> Experiment:
    conditions = {
        f"neural h={h} cost={c}": {
            **ENV,
            "mind": "neural",
            "hidden_neurons": h,
            "neuron_cost": c,
            "change_interval": 0,
        }
        for c in NEURON_COSTS
        for h in HIDDEN
    }
    return Experiment(
        "ml_size", conditions, tuple(range(1, seeds + 1)), ticks, measure_from
    )


def print_table(rows: list[Row], seeds: int) -> None:
    print(f"\n{seeds} seeds per condition; mean population (extinct runs = 0), 95% CI")
    print(f"{'condition':<24} {'extinct':>8} {'mean pop':>9} {'95% CI':>16}")
    for e in summarize(rows, "mean_population", include_extinct=True):
        extinct = f"{e['extinct']}/{e['runs']}"
        ci = f"[{float(e['ci_low']):.1f}, {float(e['ci_high']):.1f}]"
        print(f"{e['condition']:<24} {extinct:>8} {float(e['mean']):>9.1f} {ci:>16}")


def print_paired(rows: list[Row]) -> None:
    print(
        "\nExploratory (not pre-registered): paired difference to reactive, same seeds"
    )
    print(f"{'condition':<24} {'mean diff':>10} {'95% CI':>18}")
    for world in WORLDS:
        for mind in MINDS[1:]:
            diff, low, high = paired_difference(
                rows, f"{mind},{world}", f"reactive,{world}", "mean_population"
            )
            label = f"{mind},{world}"
            ci = f"[{low:.1f}, {high:.1f}]"
            print(f"{label:<24} {diff:>10.1f} {ci:>18}")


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

    def errs(entries: list[dict[str, float | int | str]]):  # type: ignore[no-untyped-def]
        means = [float(e["mean"]) for e in entries]
        lo = [m - float(e["ci_low"]) for m, e in zip(means, entries, strict=True)]
        hi = [float(e["ci_high"]) - m for m, e in zip(means, entries, strict=True)]
        return means, [lo, hi]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    if part == "compare":
        for mind in MINDS:
            means, yerr = errs([summary[f"{mind},{w}"] for w in WORLDS])
            ax.errorbar(
                list(WORLDS), means, yerr=yerr, marker="o", capsize=4, label=mind
            )
        ax.set_xlabel("environment")
        ax.set_title("Population by mind (food threshold 0.3)")
    else:
        for cost in NEURON_COSTS:
            means, yerr = errs([summary[f"neural h={h} cost={cost}"] for h in HIDDEN])
            ax.errorbar(
                HIDDEN,
                means,
                yerr=yerr,
                marker="o",
                capsize=4,
                label=f"cost {cost} per neuron",
            )
        ax.set_xlabel("hidden neurons")
        ax.set_title("Evolved network size vs neuron cost (static world)")
    ax.set_ylabel("mean population (95% bootstrap CI)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["compare", "size"], required=True)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--measure-from", type=int, default=MEASURE_FROM)
    args = parser.parse_args()

    builder = build_compare if args.part == "compare" else build_size
    experiment = builder(args.seeds, args.ticks, args.measure_from)
    out_dir = Path("outputs") / experiment.name
    rows = run_experiment(experiment, out_dir, workers=args.workers)
    print_table(rows, args.seeds)
    if args.part == "compare":
        print_paired(rows)
    plot(rows, args.part, out_dir / "summary.png")


if __name__ == "__main__":
    main()
