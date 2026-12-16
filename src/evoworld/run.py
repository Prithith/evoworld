"""Run one simulation and write its statistics to CSV.

Usage: python -m evoworld.run --seed 1 --ticks 500
"""

import argparse
import csv
from pathlib import Path

from evoworld.config import WorldConfig
from evoworld.world import World

FIELDS = [
    "tick",
    "population",
    "mean_energy",
    "mean_vision",
    "total_food",
    "births",
    "deaths",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one EvoWorld simulation.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ticks", type=int, default=500)
    parser.add_argument("--vision", type=int, default=3, help="founders' vision")
    parser.add_argument("--vision-cost", type=float, default=0.0)
    parser.add_argument("--every", type=int, default=50, help="print every N ticks")
    parser.add_argument("--out", type=Path, default=None, help="CSV output path")
    args = parser.parse_args()

    world = World(
        WorldConfig(
            seed=args.seed, vision_radius=args.vision, vision_cost=args.vision_cost
        )
    )
    out = args.out or Path("outputs") / f"run_seed{args.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"{'tick':>6} {'pop':>5} {'births':>7} {'deaths':>7} "
        f"{'mean_energy':>12} {'mean_vision':>12} {'total_food':>11}"
    )
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for _ in range(args.ticks + 1):
            s = world.stats()
            writer.writerow(s)
            if int(s["tick"]) % args.every == 0:
                print(
                    f"{int(s['tick']):>6} {int(s['population']):>5} "
                    f"{int(s['births']):>7} {int(s['deaths']):>7} "
                    f"{s['mean_energy']:>12.2f} {s['mean_vision']:>12.2f} "
                    f"{s['total_food']:>11.1f}"
                )
            world.step()
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
