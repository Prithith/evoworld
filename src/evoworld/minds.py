"""The three kinds of mind. All of them first go for food they can see.

reactive: with nothing in view, wander.
memory:   with nothing in view, go to the nearest remembered food site.
learner:  with nothing in view, go toward the region it has learned pays best
          (with some random exploration).
learner2: the same, but regions start optimistic, old information is forgotten,
          and ties go to the nearest region (docs/preregistration_learner2.md).

What an organism remembers or learns lives only in its own lifetime: children
start with an empty memory and zero learned values.
"""

import random

from evoworld.behavior import MOVES, seek_food
from evoworld.config import WorldConfig
from evoworld.food import FoodGrid
from evoworld.organism import Organism


def wrapped_delta(a: int, b: int, size: int) -> int:
    """Shortest signed distance from a to b on a wrapping axis."""
    d = (b - a) % size
    return d - size if d > size // 2 else d


def step_toward(size: int, x: int, y: int, tx: int, ty: int) -> tuple[int, int]:
    """One step along the longer wrapped axis toward (tx, ty); (0, 0) if there."""
    dx = wrapped_delta(x, tx, size)
    dy = wrapped_delta(y, ty, size)
    if dx == 0 and dy == 0:
        return (0, 0)
    if abs(dx) >= abs(dy):
        return (1 if dx > 0 else -1, 0)
    return (0, 1 if dy > 0 else -1)


def _regions_per_side(cfg: WorldConfig) -> int:
    return -(-cfg.grid_size // cfg.region_size)  # ceiling division


def region_count(cfg: WorldConfig) -> int:
    return _regions_per_side(cfg) ** 2


def region_of(x: int, y: int, cfg: WorldConfig) -> int:
    return (y // cfg.region_size) * _regions_per_side(cfg) + x // cfg.region_size


def region_center(region: int, cfg: WorldConfig) -> tuple[int, int]:
    ry, rx = divmod(region, _regions_per_side(cfg))
    half = cfg.region_size // 2
    last = cfg.grid_size - 1
    return min(rx * cfg.region_size + half, last), min(
        ry * cfg.region_size + half, last
    )


def initial_values(cfg: WorldConfig) -> list[float]:
    start = cfg.learning_optimism if cfg.mind == "learner2" else 0.0
    return [start] * region_count(cfg)


def _best_region_nearest(org: Organism, cfg: WorldConfig, rng: random.Random) -> int:
    """Highest-valued region; ties go to the nearest, then to the seeded RNG."""
    size = cfg.grid_size
    top = max(org.values)
    tied = [r for r, v in enumerate(org.values) if v >= top - 1e-9]
    if len(tied) == 1:
        return tied[0]

    def distance(region: int) -> int:
        cx, cy = region_center(region, cfg)
        return abs(wrapped_delta(org.x, cx, size)) + abs(wrapped_delta(org.y, cy, size))

    nearest = min(distance(r) for r in tied)
    closest = [r for r in tied if distance(r) == nearest]
    return closest[0] if len(closest) == 1 else rng.choice(closest)


def mind_cost(cfg: WorldConfig) -> float:
    """Energy per tick that the chosen kind of mind costs to run."""
    if cfg.mind == "memory":
        return cfg.memory_cost * cfg.memory_capacity
    if cfg.mind in ("learner", "learner2"):
        return cfg.learning_cost
    return 0.0


def choose_move_for(
    org: Organism, grid: FoodGrid, cfg: WorldConfig, rng: random.Random
) -> tuple[int, int]:
    step = seek_food(grid, org.x, org.y, org.vision, cfg.food_threshold, rng)
    if step is not None:
        return step
    size = cfg.grid_size
    if cfg.mind == "memory" and org.memory:
        tx, ty = min(
            org.memory,
            key=lambda site: (
                abs(wrapped_delta(org.x, site[0], size))
                + abs(wrapped_delta(org.y, site[1], size))
            ),
        )
        return step_toward(size, org.x, org.y, tx, ty)
    if cfg.mind in ("learner", "learner2"):
        if cfg.mind == "learner2" and not org.values:
            org.values = initial_values(cfg)
        if rng.random() < cfg.exploration_rate:
            return rng.choice(MOVES)
        if org.values:
            if cfg.mind == "learner2":
                best = _best_region_nearest(org, cfg, rng)
            else:
                best = max(range(len(org.values)), key=org.values.__getitem__)
            if org.values[best] > 0:
                cx, cy = region_center(best, cfg)
                far = abs(wrapped_delta(org.x, cx, size)) + abs(
                    wrapped_delta(org.y, cy, size)
                )
                if far > cfg.region_size // 2:
                    return step_toward(size, org.x, org.y, cx, cy)
    return rng.choice(MOVES)


def learn_from_tick(org: Organism, eaten: float, cfg: WorldConfig) -> None:
    """Update what the organism remembers or has learned after this tick's meal."""
    if cfg.mind == "memory":
        site = (org.x, org.y)
        if eaten > 0 and eaten >= cfg.food_threshold:
            if site in org.memory:
                org.memory.remove(site)
            org.memory.append(site)
            if len(org.memory) > cfg.memory_capacity:
                org.memory.pop(0)
        elif site in org.memory:
            org.memory.remove(site)  # the site no longer pays
    elif cfg.mind == "learner":
        if not org.values:
            org.values = initial_values(cfg)
        region = region_of(org.x, org.y, cfg)
        org.values[region] += cfg.learning_rate * (eaten - org.values[region])
    elif cfg.mind == "learner2":
        if not org.values:
            org.values = initial_values(cfg)
        here = region_of(org.x, org.y, cfg)
        for region, value in enumerate(org.values):
            if region == here:
                org.values[region] += cfg.learning_rate * (eaten - value)
            else:
                org.values[region] += cfg.forget_rate * (cfg.learning_optimism - value)
