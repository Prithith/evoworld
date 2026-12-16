"""Does costly vision evolve to be smaller? (EvoWorld experiment 1)

Conditions: vision cost x founding vision. Founding from both a low and a high
vision shows whether the outcome depends on where evolution began. Metric: the
population's mean vision averaged over the last 1000 ticks, over surviving runs.
Extinct runs are counted separately and never averaged in.

Usage: python scripts/vision_cost_experiment.py [--seeds 20] [--workers N]
Output: outputs/vision_cost/results.csv, manifest.json, summary.png
"""

import argparse
import os
from pathlib import Path

from evoworld.experiment import Experiment, Row, run_experiment, summarize

COSTS = [0.0, 0.05, 0.1, 0.2]
FOUNDERS = [1, 8]
MIN_SURVIVORS = 5  # report no interval from fewer surviving runs than this


def build(seeds: int) -> Experiment:
    conditions = {
        f"cost={cost},founders={founders}": {
            "vision_cost": cost,
            "vision_radius": founders,
        }
        for cost in COSTS
        for founders in FOUNDERS
    }
    return Experiment(
        name="vision_cost",
        conditions=conditions,
        seeds=tuple(range(1, seeds + 1)),
        ticks=4000,
        measure_from=3000,
    )


def plot(summary: list[dict[str, float | int | str]], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the plot (pip install matplotlib)")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for founders in FOUNDERS:
        entries = [e for e in summary if str(e["condition"]).endswith(f"={founders}")]
        entries = [e for e in entries if int(e["alive"]) >= MIN_SURVIVORS]
        costs = [float(str(e["condition"]).split(",")[0][5:]) for e in entries]
        means = [float(e["mean"]) for e in entries]
        lows = [m - float(e["ci_low"]) for m, e in zip(means, entries, strict=True)]
        highs = [float(e["ci_high"]) - m for m, e in zip(means, entries, strict=True)]
        ax.errorbar(
            costs,
            means,
            yerr=[lows, highs],
            marker="o",
            capsize=4,
            label=f"founding vision {founders}",
        )
    ax.set_xlabel("vision cost per unit of vision, per tick")
    ax.set_ylabel("evolved mean vision (95% bootstrap CI)")
    ax.set_title("Evolved vision vs vision cost (cells with too few survivors omitted)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"Wrote {path}")


def print_table(rows: list[Row], seeds: int) -> None:
    print(f"\n{seeds} seeds per condition; mean vision, 95% bootstrap CI")
    print(f"{'condition':<24} {'extinct':>8} {'mean':>7} {'95% CI':>17}")
    for e in summarize(rows, "mean_vision"):
        extinct = f"{e['extinct']}/{e['runs']}"
        if int(e["alive"]) < MIN_SURVIVORS:
            note = f"too few survivors ({e['alive']})"
            print(f"{e['condition']:<24} {extinct:>8}   {note}")
        else:
            ci = f"[{float(e['ci_low']):.2f}, {float(e['ci_high']):.2f}]"
            print(
                f"{e['condition']:<24} {extinct:>8} {float(e['mean']):>7.2f} {ci:>17}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    experiment = build(args.seeds)
    out_dir = Path("outputs") / experiment.name
    rows = run_experiment(experiment, out_dir, workers=args.workers)

    print_table(rows, args.seeds)
    plot(summarize(rows, "mean_vision"), out_dir / "summary.png")


if __name__ == "__main__":
    main()
