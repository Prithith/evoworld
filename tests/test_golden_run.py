"""Pins the model's exact output. If a change to the model rules makes these
fail, that is deliberate science: re-record the values and say why in the commit.
A pure refactor or speed-up must never change them."""

import hashlib
import json

import pytest

from evoworld.config import WorldConfig
from evoworld.world import World

GOLDEN = [
    (
        {"seed": 1},
        300,
        64,
        "4d2f9da889602d88f65e7498399222080f6fd471df2cbf7242b113d66b92b591",
    ),
    (
        {"seed": 2, "vision_radius": 1, "vision_cost": 0.05},
        400,
        66,
        "5fceeb33d1c36037630d98d56d2072528e7fbb9380b4c7aa6272a291988473fb",
    ),
    (
        {"seed": 3, "vision_radius": 8},
        200,
        62,
        "a6f2efe35a606535b7ed832d2675ae705de7c2f41ba5ca251df4a08e6a233ebb",
    ),
]


@pytest.mark.parametrize(("overrides", "ticks", "population", "digest"), GOLDEN)
def test_model_output_matches_the_recorded_run(overrides, ticks, population, digest):
    world = World(WorldConfig(**overrides))
    world.run(ticks)
    snapshot = json.dumps(world.snapshot(), sort_keys=True).encode()
    assert len(world.organisms) == population
    assert hashlib.sha256(snapshot).hexdigest() == digest
