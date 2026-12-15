import random

from evoworld.food import FoodGrid

# The five legal moves: stay, right, left, down, up.
MOVES: list[tuple[int, int]] = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
# The four neighbouring cells (a move without "stay").
NEIGHBOURS: list[tuple[int, int]] = MOVES[1:]


def _sign(n: int) -> int:
    return 1 if n > 0 else -1


def choose_move(
    grid: FoodGrid,
    x: int,
    y: int,
    vision_radius: int,
    food_threshold: float,
    rng: random.Random,
) -> tuple[int, int]:
    """Reactive rule: step toward the nearest visible food, else wander.

    Vision is a diamond of Manhattan radius `vision_radius`. A cell only counts
    as food if it holds at least `food_threshold` (otherwise organisms would sit
    on a trickle of regrowth and starve). Ties between equally near food cells,
    and between the two axes of a diagonal target, are broken with the run's
    seeded RNG so no direction is favoured.
    """
    best = vision_radius + 1
    nearest: list[tuple[int, int]] = []
    for dy in range(-vision_radius, vision_radius + 1):
        for dx in range(-vision_radius, vision_radius + 1):
            dist = abs(dx) + abs(dy)
            if dist > vision_radius:
                continue
            food = grid.food_at(x + dx, y + dy)
            if food <= 0 or food < food_threshold:
                continue
            if dist < best:
                best, nearest = dist, [(dx, dy)]
            elif dist == best:
                nearest.append((dx, dy))

    if not nearest:
        return rng.choice(MOVES)

    tx, ty = rng.choice(nearest)
    if tx == 0 and ty == 0:
        return (0, 0)
    step_x = tx != 0 and (ty == 0 or rng.random() < 0.5)
    return (_sign(tx), 0) if step_x else (0, _sign(ty))
