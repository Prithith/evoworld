"""Record a simulation run as plain data for the browser viewer (viewer.py).

The recorder only reads the world; it never changes it.
"""

import math
from typing import Any

from evoworld.config import WorldConfig
from evoworld.world import World


def _num(value: float) -> float | None:
    return None if math.isnan(value) else round(value, 3)


def record_run(
    config: WorldConfig,
    ticks: int,
    every: int = 5,
    skip: int = 0,
    label: str | None = None,
) -> dict[str, Any]:
    """Run `skip` unrecorded ticks, then record `ticks` ticks.

    A frame is saved every `every` ticks (and one at the start).
    """
    if every < 1 or ticks < 1 or skip < 0:
        raise ValueError("every and ticks must be >= 1 and skip >= 0")
    world = World(config)
    world.run(skip)

    masks: list[list[int]] = []
    genomes: dict[str, list[float]] = {}
    frames: list[dict[str, Any]] = []
    series: dict[str, list[float | None]] = {
        k: []
        for k in (
            "tick",
            "population",
            "mean_energy",
            "mean_vision",
            "total_food",
            "births",
            "deaths",
        )
    }

    def add_frame() -> None:
        fertile = world.grid.fertile_snapshot()
        mask_index = -1
        if fertile is not None:
            flat = [int(v) for row in fertile for v in row]
            if flat not in masks:
                masks.append(flat)
            mask_index = masks.index(flat)
        orgs = []
        for o in world.organisms:
            if o.genome and str(o.id) not in genomes:
                genomes[str(o.id)] = [round(w, 3) for w in o.genome]
            qmax = [round(max(row), 1) for row in o.q]
            qact = [row.index(max(row)) for row in o.q]
            orgs.append(
                [
                    o.id,
                    o.x,
                    o.y,
                    round(o.energy, 2),
                    o.vision,
                    [list(site) for site in o.memory],
                    [round(v, 2) for v in o.values],
                    qmax,
                    qact,
                ]
            )
        frames.append(
            {
                "t": world.tick,
                "food": [round(v, 2) for row in world.grid.snapshot() for v in row],
                "mask": mask_index,
                "orgs": orgs,
            }
        )

    def add_stats() -> None:
        for key, value in world.stats().items():
            series[key].append(_num(value))

    add_frame()
    add_stats()
    for step in range(1, ticks + 1):
        world.step()
        add_stats()
        if step % every == 0:
            add_frame()

    return {
        "label": label or config.mind,
        "cfg": config.to_dict(),
        "every": every,
        "series": series,
        "masks": masks,
        "frames": frames,
        "genomes": genomes,
    }
