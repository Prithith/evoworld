import json

import pytest

from evoworld.config import WorldConfig
from evoworld.organism import Organism
from evoworld.world import World


def make_world(organisms, **overrides):
    params = {"grid_size": 10, "vision_radius": 3, "regrowth_rate": 0.05}
    params.update(overrides)
    return World(WorldConfig(seed=1, **params), organisms=organisms)


def empty_the_grid(world):
    for y in range(world.grid.size):
        for x in range(world.grid.size):
            world.grid.take(x, y)


def test_organism_on_food_stays_eats_and_pays_metabolism():
    world = make_world([Organism(0, 2, 2, 10.0)])
    world.step()
    org = world.organisms[0]
    assert (org.x, org.y) == (2, 2)  # food underfoot, so no move
    assert org.energy == pytest.approx(10.0 + 5.0 - 0.2)
    assert world.grid.food_at(2, 2) == pytest.approx(0.05)  # eaten, then regrown


def test_moving_costs_energy_and_reaches_adjacent_food():
    world = make_world([Organism(0, 2, 2, 10.0)])
    world.grid.take(2, 2)  # nothing underfoot; all 4 neighbours are full
    world.step()
    org = world.organisms[0]
    assert abs(org.x - 2) + abs(org.y - 2) == 1
    assert org.energy == pytest.approx(10.0 - 0.5 + 5.0 - 0.2)


def test_organism_steps_toward_the_only_visible_food():
    world = make_world([Organism(0, 0, 0, 10.0)])
    empty_the_grid(world)
    world.grid.regrow()  # regrowth 0.05 is below the food threshold
    world.grid._cells[0][3] = 5.0  # single food cell at (x=3, y=0)
    world.step()
    assert (world.organisms[0].x, world.organisms[0].y) == (1, 0)


def test_organism_sees_food_across_the_wrapping_edge():
    world = make_world([Organism(0, 0, 0, 10.0)])
    empty_the_grid(world)
    world.grid._cells[0][9] = 5.0  # (x=9, y=0) is one step left of (0, 0)
    world.step()
    assert (world.organisms[0].x, world.organisms[0].y) == (9, 0)


def test_organism_with_no_energy_left_is_removed():
    world = make_world([Organism(0, 5, 5, 0.1)], regrowth_rate=0)
    empty_the_grid(world)
    world.step()
    assert world.organisms == []


def test_population_never_grows_without_reproduction():
    world = World(WorldConfig(seed=3))
    previous = len(world.organisms)
    for _ in range(200):
        world.step()
        assert len(world.organisms) <= previous
        previous = len(world.organisms)


def test_same_seed_gives_identical_runs_and_different_seed_differs():
    a, b, c = (World(WorldConfig(seed=s)) for s in (5, 5, 6))
    for w in (a, b, c):
        w.run(150)
    assert a.snapshot() == b.snapshot()
    assert a.snapshot() != c.snapshot()


def test_snapshot_is_plain_json_data():
    world = World(WorldConfig(seed=1))
    world.run(5)
    restored = json.loads(json.dumps(world.snapshot()))
    assert restored["tick"] == 5
    assert len(restored["food"]) == 30
