import json

import pytest

from evoworld.config import WorldConfig
from evoworld.organism import Organism
from evoworld.world import World


def organism(i, x, y, energy, vision=3):
    return Organism(i, x, y, energy, vision)


def make_world(organisms, **overrides):
    params = {
        "grid_size": 10,
        "vision_radius": 3,
        "vision_max": 4,
        "regrowth_rate": 0.05,
    }
    params.update(overrides)
    return World(WorldConfig(seed=1, **params), organisms=organisms)


def empty_the_grid(world):
    for y in range(world.grid.size):
        for x in range(world.grid.size):
            world.grid.take(x, y)


def test_organism_on_food_stays_eats_and_pays_metabolism():
    world = make_world([organism(0, 2, 2, 10.0)])
    world.step()
    org = world.organisms[0]
    assert (org.x, org.y) == (2, 2)  # food underfoot, so no move
    assert org.energy == pytest.approx(10.0 + 5.0 - 0.2)
    assert world.grid.food_at(2, 2) == pytest.approx(0.05)  # eaten, then regrown


def test_moving_costs_energy_and_reaches_adjacent_food():
    world = make_world([organism(0, 2, 2, 10.0)])
    world.grid.take(2, 2)  # nothing underfoot; all 4 neighbours are full
    world.step()
    org = world.organisms[0]
    assert abs(org.x - 2) + abs(org.y - 2) == 1
    assert org.energy == pytest.approx(10.0 - 0.5 + 5.0 - 0.2)


def test_organism_steps_toward_the_only_visible_food():
    world = make_world([organism(0, 0, 0, 10.0)])
    empty_the_grid(world)
    world.grid.regrow()  # regrowth 0.05 is below the food threshold
    world.grid._cells[0][3] = 5.0  # single food cell at (x=3, y=0)
    world.step()
    assert (world.organisms[0].x, world.organisms[0].y) == (1, 0)


def test_organism_sees_food_across_the_wrapping_edge():
    world = make_world([organism(0, 0, 0, 10.0)])
    empty_the_grid(world)
    world.grid._cells[0][9] = 5.0  # (x=9, y=0) is one step left of (0, 0)
    world.step()
    assert (world.organisms[0].x, world.organisms[0].y) == (9, 0)


def test_organism_with_no_energy_left_is_removed():
    world = make_world([organism(0, 5, 5, 0.1)], regrowth_rate=0)
    empty_the_grid(world)
    world.step()
    assert world.organisms == []


def test_population_never_grows_when_reproduction_is_effectively_off():
    world = World(WorldConfig(seed=3, reproduction_threshold=1e9))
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


def test_parent_above_threshold_reproduces_once_and_pays_the_cost():
    world = make_world([organism(0, 5, 5, 30.0)])
    world.step()
    parent, child = world.organisms
    assert parent.energy == pytest.approx(30.0 + 5.0 - 0.2 - 12.0)
    assert child.energy == 10.0  # newborns do not act in their birth tick
    assert abs(child.x - 5) + abs(child.y - 5) == 1
    assert (world.births, world.deaths) == (1, 0)


def test_organism_below_threshold_does_not_reproduce():
    world = make_world([organism(0, 5, 5, 10.0)])  # 10 + 5 - 0.2 = 14.8 < 20
    world.step()
    assert len(world.organisms) == 1
    assert world.births == 0


def test_births_and_deaths_account_for_the_population_change():
    world = World(WorldConfig(seed=4))
    for _ in range(100):
        before = len(world.organisms)
        world.step()
        assert len(world.organisms) == before + world.births - world.deaths


def test_vision_costs_energy_every_tick():
    world = make_world([organism(0, 2, 2, 10.0, vision=3)], vision_cost=0.1)
    world.step()  # food underfoot: no move, eat 5, pay 0.2 + 3 * 0.1
    assert world.organisms[0].energy == pytest.approx(10.0 + 5.0 - 0.2 - 0.3)


def test_child_inherits_vision_when_mutation_is_off():
    world = make_world([organism(0, 5, 5, 30.0, vision=2)], mutation_rate=0.0)
    world.step()
    assert [o.vision for o in world.organisms] == [2, 2]


def test_mutation_changes_vision_by_one_and_respects_the_bounds():
    for seed in range(30):
        config = WorldConfig(
            seed=seed,
            grid_size=10,
            vision_radius=0,
            vision_max=2,
            mutation_rate=1.0,
        )
        world = World(config, organisms=[organism(0, 5, 5, 30.0, vision=0)])
        world.step()
        assert world.organisms[1].vision in (0, 1)  # -1 is clamped to 0


def patch_world(**overrides):
    params = {
        "grid_size": 12,
        "vision_max": 3,
        "vision_radius": 2,
        "patch_count": 1,
        "patch_size": 3,
        "initial_organisms": 0,
    }
    params.update(overrides)
    return World(WorldConfig(seed=1, **params))


def test_food_exists_and_regrows_only_inside_patches():
    world = patch_world(regrowth_rate=0.5)
    fertile = world.snapshot()["fertile"]
    cells = [(x, y) for y in range(12) for x in range(12) if fertile[y][x]]
    assert len(cells) == 9
    assert world.grid.total_food() == pytest.approx(9 * 5.0)  # nothing outside
    x, y = cells[0]
    world.grid.take(x, y)
    outside = next((x, y) for y in range(12) for x in range(12) if not fertile[y][x])
    world.grid.regrow()
    assert world.grid.food_at(x, y) == pytest.approx(0.5)
    assert world.grid.food_at(*outside) == 0.0


def test_patches_jump_on_schedule_and_never_when_static():
    moving = patch_world(change_interval=5)
    before = moving.snapshot()["fertile"]
    moving.run(4)
    assert moving.snapshot()["fertile"] == before
    moving.run(1)  # tick 5: the patch jumps
    assert moving.snapshot()["fertile"] != before

    static = patch_world(change_interval=0)
    before = static.snapshot()["fertile"]
    static.run(30)
    assert static.snapshot()["fertile"] == before


def test_environment_does_not_disturb_the_organisms_random_stream():
    # Same seed: initial organism placement is identical with or without patches.
    plain = World(WorldConfig(seed=7, grid_size=12, vision_max=3, vision_radius=2))
    patchy = World(
        WorldConfig(seed=7, grid_size=12, vision_max=3, vision_radius=2, patch_count=2)
    )
    assert [(o.x, o.y) for o in plain.organisms] == [
        (o.x, o.y) for o in patchy.organisms
    ]


def test_memory_organism_heads_for_a_remembered_site_and_forgets_empty_ones():
    world = make_world([], mind="memory")
    empty_the_grid(world)
    org = organism(0, 0, 0, 10.0, vision=1)
    org.memory = [(3, 0)]
    world.organisms = [org]
    world.step()
    assert (org.x, org.y) == (1, 0)  # one step toward the site

    org.x, org.y, org.memory = 3, 0, [(3, 0)]
    world.step()  # standing on the site, but it holds no food any more
    assert org.memory == []


def test_memory_site_is_wrapped_the_short_way_round():
    world = make_world([], mind="memory")
    empty_the_grid(world)
    org = organism(0, 0, 0, 10.0, vision=1)
    org.memory = [(9, 0)]  # one step left across the edge of a 10-wide grid
    world.organisms = [org]
    world.step()
    assert (org.x, org.y) == (9, 0)


def test_organism_remembers_where_it_ate_and_pays_for_memory():
    world = make_world(
        [organism(0, 2, 2, 10.0)], mind="memory", memory_cost=0.1, memory_capacity=3
    )
    world.step()  # eats 5 where it stands
    org = world.organisms[0]
    assert org.memory == [(2, 2)]
    assert org.energy == pytest.approx(10.0 + 5.0 - 0.2 - 3 * 0.1)


def test_learner_value_moves_toward_the_reward_and_costs_energy():
    world = make_world(
        [organism(0, 2, 2, 10.0)], mind="learner", learning_cost=0.1, grid_size=20
    )
    world.step()
    org = world.organisms[0]
    assert max(org.values) == pytest.approx(0.2 * 5.0)  # learning_rate * reward
    assert org.energy == pytest.approx(10.0 + 5.0 - 0.2 - 0.1)


def test_learner_heads_toward_the_best_region_when_nothing_is_visible():
    world = make_world(
        [], mind="learner", exploration_rate=0.0, grid_size=20, vision_max=4
    )
    empty_the_grid(world)
    org = organism(0, 0, 0, 10.0, vision=1)
    org.values = [0.0] * 16
    org.values[15] = 3.0  # region (3, 3), centred on (17, 17): 3 steps away, wrapped
    world.organisms = [org]
    world.step()
    assert (org.x, org.y) == (19, 0)


def test_learner2_starts_optimistic_and_forgets_unvisited_regions():
    world = make_world(
        [organism(0, 2, 2, 10.0)],
        mind="learner2",
        grid_size=20,
        vision_max=4,
        learning_optimism=1.0,
        forget_rate=0.5,
    )
    world.step()  # eats 5 in region 0, so region 0 moves toward 5
    org = world.organisms[0]
    assert org.values[0] == pytest.approx(1.0 + 0.2 * (5.0 - 1.0))
    assert org.values[1] == pytest.approx(1.0)  # unvisited: still at optimism
    org.values[1] = 0.0
    world.step()
    assert org.values[1] == pytest.approx(0.5)  # drifted halfway back to 1.0


def test_learner2_breaks_ties_toward_the_nearest_region():
    world = make_world(
        [], mind="learner2", exploration_rate=0.0, grid_size=20, vision_max=4
    )
    empty_the_grid(world)
    org = organism(0, 12, 2, 10.0, vision=1)  # inside region (2, 0), nothing visible
    org.values = [1.0] * 16  # every region looks equally good
    world.organisms = [org]
    world.step()
    # The nearest region centre is (12, 2) itself, so it stays put and wanders.
    assert abs(org.x - 12) + abs(org.y - 2) <= 1


def test_neural_genome_size_matches_the_network_and_children_inherit_with_mutation():
    from evoworld.minds import genome_length

    assert genome_length(WorldConfig(seed=1, hidden_neurons=0)) == 40
    assert genome_length(WorldConfig(seed=1, hidden_neurons=4)) == 4 * 8 + 5 * 5

    for rate, same in ((0.0, True), (1.0, False)):
        world = make_world(
            [], mind="neural", weight_mutation_rate=rate, weight_mutation_sigma=0.5
        )
        parent = organism(0, 5, 5, 40.0)
        parent.genome = [0.1] * 57
        world.organisms = [parent]
        world.step()
        child = world.organisms[1]
        assert len(child.genome) == 57
        assert (child.genome == parent.genome) is same


def test_neural_organism_follows_the_food_and_pays_per_neuron():
    world = make_world([], mind="neural", hidden_neurons=0, neuron_cost=0.5)
    org = organism(0, 2, 2, 10.0)
    org.genome = [0.0] * 40
    org.genome[0 * 8 + 0] = 5.0  # stay <- food here
    org.genome[1 * 8 + 5] = 5.0  # move right <- food direction x
    world.organisms = [org]
    world.step()  # food underfoot: stays, eats 5, pays metabolism and 0 neurons
    assert (org.x, org.y) == (2, 2)
    assert org.energy == pytest.approx(10.0 + 5.0 - 0.2)

    world = make_world([], mind="neural", hidden_neurons=2, neuron_cost=0.5)
    org = organism(0, 2, 2, 10.0)
    org.genome = [0.0] * (2 * 8 + 5 * 3)
    world.organisms = [org]
    world.step()  # all-zero network: stays, eats, pays 2 neurons * 0.5
    assert org.energy == pytest.approx(10.0 + 5.0 - 0.2 - 1.0)


def test_q_learning_update_moves_the_table_toward_reward_plus_discounted_value():
    from evoworld.minds import initial_q, learn_from_tick, region_of

    cfg = WorldConfig(
        seed=1, mind="qlearner", grid_size=20, vision_max=4, learning_rate=0.5
    )
    org = organism(0, 2, 2, 10.0)
    org.q = initial_q(cfg)
    start_value = org.q[0][0]
    assert start_value == pytest.approx(1.0 / (1.0 - 0.9))  # optimistic start
    learn_from_tick(org, 5.0, cfg, move=(0, 0), start=(2, 2))
    expected = start_value + 0.5 * (5.0 + 0.9 * start_value - start_value)
    assert org.q[region_of(2, 2, cfg)][0] == pytest.approx(expected)


def test_patches_wait_for_the_warm_up_before_jumping():
    world = patch_world(change_interval=5, change_start=12)
    before = world.snapshot()["fertile"]
    world.run(12)  # ticks 5 and 10 are inside the warm-up
    assert world.snapshot()["fertile"] == before
    world.run(3)  # tick 15 is the first jump
    assert world.snapshot()["fertile"] != before
