"""Plot one run's CSV: python scripts/plot_run.py outputs/run_seed1.csv"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    path = Path(sys.argv[1])
    with path.open() as f:
        rows = list(csv.DictReader(f))
    ticks = [float(r["tick"]) for r in rows]

    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    for ax, field, label in zip(
        axes,
        ["population", "mean_energy", "mean_vision", "total_food"],
        ["Population", "Mean energy", "Mean vision", "Total food"],
        strict=True,
    ):
        ax.plot(ticks, [float(r[field]) for r in rows])
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Tick")
    fig.suptitle(f"EvoWorld run: {path.name}")
    out = path.with_suffix(".png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
