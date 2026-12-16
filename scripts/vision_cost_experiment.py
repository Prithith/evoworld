"""Does costly vision evolve to be smaller? (first EvoWorld experiment)

For each vision cost and each founding vision, run many seeds and record the
population's mean vision averaged over the last 500 ticks. Starting from both a
low and a high founding vision shows whether the outcome depends on where
evolution began. Runs that go extinct are counted separately, never averaged in.

Usage: python scripts/vision_cost_experiment.py
"""

import csv
import math
import time
from pathlib import Path
from statistics import mean, stdev

from evoworld.config import WorldConfig
from evoworld.world import World

COSTS = [0.0, 0.05, 0.1, 0.2]
FOUNDER_VISIONS = [1, 8]
SEEDS = list(range(1, 11))
TICKS = 1500
MEASURE_FROM = 1000  # average mean vision over ticks MEASURE_FROM+1 .. TICKS


def run_one(seed: int, cost: float, founders: int) -> tuple[float, int]:
    """Return (mean vision while alive in the measuring window, final population).

    The vision is NaN if the population is extinct for the whole window.
    """
    config = WorldConfig(seed=seed, vision_radius=founders, vision_cost=cost)
    world = World(config)
    samples: list[float] = []
    for _ in range(TICKS):
        world.step()
        if world.tick > MEASURE_FROM and world.organisms:
            samples.append(world.stats()["mean_vision"])
    return (mean(samples) if samples else math.nan), len(world.organisms)


def main() -> None:
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    rows: list[dict[str, float | int]] = []
    start = time.time()
    for cost in COSTS:
        for founders in FOUNDER_VISIONS:
            for seed in SEEDS:
                vision, pop = run_one(seed, cost, founders)
                rows.append(
                    {
                        "vision_cost": cost,
                        "founder_vision": founders,
                        "seed": seed,
                        "mean_vision": vision,
                        "final_population": pop,
                    }
                )
            elapsed = time.time() - start
            print(f"cost={cost} founders={founders} done ({elapsed:.0f}s)")

    with (out / "vision_cost_experiment.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"\n{len(SEEDS)} seeds per cell; mean vision over the last "
        f"{TICKS - MEASURE_FROM} ticks (surviving runs only), mean +- standard error"
    )
    print(
        f"{'cost':>6} {'founders':>9} {'extinct':>8} {'mean_vision':>12} "
        f"{'+-SE':>6} {'min':>6} {'max':>6}"
    )
    for cost in COSTS:
        for founders in FOUNDER_VISIONS:
            cell = [
                r
                for r in rows
                if r["vision_cost"] == cost and r["founder_vision"] == founders
            ]
            v = [float(r["mean_vision"]) for r in cell if r["final_population"] > 0]
            label = f"{len(cell) - len(v)}/{len(cell)}"
            if len(v) >= 2:
                se = stdev(v) / math.sqrt(len(v))
                print(
                    f"{cost:>6} {founders:>9} {label:>8} {mean(v):>12.2f} "
                    f"{se:>6.2f} {min(v):>6.2f} {max(v):>6.2f}"
                )
            else:
                print(f"{cost:>6} {founders:>9} {label:>8} {'-':>12}")


if __name__ == "__main__":
    main()
