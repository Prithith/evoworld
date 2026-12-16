import pytest

from evoworld.config import WorldConfig
from evoworld.food import FoodGrid


def make_grid(**overrides):
    params = {
        "grid_size": 5,
        "vision_radius": 1,
        "vision_max": 2,
        "food_cap": 5.0,
        "regrowth_rate": 0.05,
    }
    params.update(overrides)
    return FoodGrid(WorldConfig(seed=1, **params))


def test_grid_starts_full():
    grid = make_grid()
    assert grid.size == 5
    assert all(v == 5.0 for row in grid.snapshot() for v in row)
    assert grid.total_food() == pytest.approx(125.0)


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (0, 0, (0, 0)),
        (5, 0, (0, 0)),
        (-1, 0, (4, 0)),
        (0, -1, (0, 4)),
        (7, 12, (2, 2)),
        (-6, -6, (4, 4)),
    ],
)
def test_wrap_maps_coordinates_onto_the_grid(x, y, expected):
    assert make_grid().wrap(x, y) == expected


def test_take_empties_only_that_cell():
    grid = make_grid()
    assert grid.take(1, 2) == 5.0
    assert grid.food_at(1, 2) == 0.0
    assert grid.food_at(2, 1) == 5.0  # x and y not swapped
    assert grid.food_at(1, 3) == 5.0  # same column, different row
    assert grid.total_food() == pytest.approx(120.0)


def test_take_from_an_empty_cell_returns_zero():
    grid = make_grid()
    grid.take(0, 0)
    assert grid.take(0, 0) == 0.0


def test_take_uses_wrapped_coordinates():
    grid = make_grid()
    assert grid.take(-1, -1) == 5.0
    assert grid.food_at(4, 4) == 0.0


def test_regrow_adds_the_regrowth_rate():
    grid = make_grid()
    grid.take(0, 0)
    grid.regrow()
    assert grid.food_at(0, 0) == pytest.approx(0.05)


def test_regrow_never_exceeds_the_cap():
    grid = make_grid(food_cap=1.0, regrowth_rate=0.4)
    grid.take(0, 0)
    for _ in range(3):
        grid.regrow()
    assert grid.food_at(0, 0) == 1.0  # 0.4, 0.8, then capped (not 1.2)
    assert grid.food_at(3, 3) == 1.0  # cells that were already full stay at the cap


def test_zero_regrowth_leaves_an_empty_cell_empty():
    grid = make_grid(regrowth_rate=0)
    grid.take(0, 0)
    grid.regrow()
    assert grid.food_at(0, 0) == 0.0


def test_snapshot_is_a_copy():
    grid = make_grid()
    snap = grid.snapshot()
    snap[0][0] = -99.0
    assert grid.food_at(0, 0) == 5.0
    assert len(snap) == 5 and all(len(row) == 5 for row in snap)
