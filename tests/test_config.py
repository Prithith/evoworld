import math

import pytest

from evoworld.config import WorldConfig


def test_defaults_are_valid():
    cfg = WorldConfig(seed=1)
    assert cfg.grid_size == 30
    assert cfg.move_cost == 0.5


def test_config_is_immutable():
    cfg = WorldConfig(seed=1)
    with pytest.raises(AttributeError):
        setattr(cfg, "grid_size", 5)  # noqa: B010


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("grid_size", 0),
        ("grid_size", 1),
        ("grid_size", -5),
        ("food_cap", 0),
        ("food_cap", math.inf),
        ("regrowth_rate", -0.1),
        ("initial_organisms", -1),
        ("initial_energy", 0),
        ("move_cost", -0.5),
        ("move_cost", math.nan),
        ("metabolism_cost", -0.1),
        ("vision_radius", -1),
        ("vision_max", -1),
        ("food_threshold", -0.5),
        ("mutation_rate", -0.1),
        ("mutation_rate", 1.5),
        ("vision_cost", -0.1),
        ("patch_count", -1),
        ("patch_size", 0),
        ("change_interval", -5),
        ("change_start", -1),
        ("mind", "telepathy"),
        ("memory_capacity", 0),
        ("memory_cost", -0.1),
        ("learning_cost", -0.1),
        ("learning_rate", 0),
        ("learning_rate", 1.5),
        ("exploration_rate", 2),
        ("region_size", 0),
        ("hidden_neurons", -1),
        ("neuron_cost", -0.1),
        ("weight_mutation_rate", 2),
        ("weight_mutation_sigma", -0.1),
        ("discount", 1),
    ],
)
def test_invalid_values_raise_value_error(field, value):
    kwargs = {"seed": 1}
    kwargs[field] = value
    with pytest.raises(ValueError, match=field):
        WorldConfig(**kwargs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("grid_size", 10.0),
        ("grid_size", "30"),
        ("grid_size", True),
        ("initial_organisms", 2.5),
        ("move_cost", "0.5"),
        ("move_cost", True),
        ("seed", None),
        ("seed", True),
    ],
)
def test_wrong_types_raise_type_error(field, value):
    kwargs = {"seed": 1}
    kwargs[field] = value
    with pytest.raises(TypeError, match=field):
        WorldConfig(**kwargs)


def test_round_trip_through_plain_data():
    cfg = WorldConfig(seed=7, grid_size=12, vision_max=3, move_cost=1.0)
    assert WorldConfig(**cfg.to_dict()) == cfg


@pytest.mark.parametrize(
    "overrides",
    [
        {"grid_size": 2, "vision_radius": 0, "vision_max": 0},
        {"regrowth_rate": 0},
        {"initial_organisms": 0},
        {"move_cost": 0},
        {"metabolism_cost": 0},
        {"vision_radius": 0},
        {"mutation_rate": 0},
        {"mutation_rate": 1},
        {"vision_cost": 0},
        {"food_threshold": 0},
        {"food_cap": 0.001},
        {"initial_energy": 0.001},
    ],
)
def test_boundary_values_are_accepted(overrides):
    WorldConfig(seed=1, **overrides)


def test_vision_window_may_not_wrap_onto_itself():
    with pytest.raises(ValueError, match="vision_max"):
        WorldConfig(seed=1, grid_size=6, vision_radius=0, vision_max=3)
    WorldConfig(seed=1, grid_size=7, vision_radius=0, vision_max=3)


def test_founding_vision_may_not_exceed_the_maximum():
    with pytest.raises(ValueError, match="vision_radius"):
        WorldConfig(seed=1, vision_radius=5, vision_max=4)


def test_reproduction_may_not_create_energy():
    with pytest.raises(ValueError, match="reproduction_cost"):
        WorldConfig(seed=1, reproduction_cost=8.0, offspring_energy=10.0)


def test_parent_must_survive_reproducing():
    with pytest.raises(ValueError, match="reproduction_threshold"):
        WorldConfig(seed=1, reproduction_threshold=12.0, reproduction_cost=12.0)
