"""Pins the model's exact output. If a change to the model rules makes these
fail, that is deliberate science: re-record the values and say why in the commit.
A pure refactor or speed-up must never change them."""

import hashlib
import json

import pytest

from evoworld.config import WorldConfig
from evoworld.world import World

PATCHES = {
    "patch_count": 4,
    "patch_size": 5,
    "regrowth_rate": 0.3,
    "vision_radius": 2,
    "mutation_rate": 0.0,
}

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
    (
        {"seed": 1, "mind": "memory", "change_interval": 100, **PATCHES},
        600,
        50,
        "65504076c04f5fc68f0ef8f240aff9750e5b3eabad07d807bcfb491efed634be",
    ),
    (
        {"seed": 2, "mind": "learner", "change_interval": 100, **PATCHES},
        600,
        0,
        "6e5b18e39d3adf341dc59105d363b8e65bced71690dc9fd3859846d58deb1dfa",
    ),
    (
        {"seed": 3, "mind": "reactive", "change_interval": 0, **PATCHES},
        600,
        39,
        "9dc5efe8cb398c60b3674cf35bb0269a123f91804c8944e8c9c5028b8db187be",
    ),
    (
        {"seed": 4, "mind": "learner2", "change_interval": 100, **PATCHES},
        600,
        36,
        "f7ad5ba7bac86625c10e5cb2af20dc9fc382c66c3dcdcdc019ff996a5fed20c2",
    ),
    (
        {
            "seed": 5,
            "mind": "neural",
            "hidden_neurons": 4,
            "change_interval": 0,
            "food_threshold": 0.3,
            **PATCHES,
        },
        500,
        37,
        "087bb9e28dce0005f43546e48343df63538e48e82a5ca6707e0f2ef0ff3ca55e",
    ),
    (
        {
            "seed": 6,
            "mind": "qlearner",
            "change_interval": 100,
            "food_threshold": 0.3,
            **PATCHES,
        },
        500,
        12,
        "c67a18528e7603928c7969c03f2a044ac2720f401f557295b351571684805808",
    ),
]


@pytest.mark.parametrize(("overrides", "ticks", "population", "digest"), GOLDEN)
def test_model_output_matches_the_recorded_run(overrides, ticks, population, digest):
    world = World(WorldConfig(**overrides))
    world.run(ticks)
    snap = world.snapshot()
    state = {
        "tick": snap["tick"],
        "food": snap["food"],
        "organisms": [
            {k: o[k] for k in ("id", "x", "y", "energy", "vision")}
            for o in snap["organisms"]
        ],
    }
    snapshot = json.dumps(state, sort_keys=True).encode()
    assert len(world.organisms) == population
    assert hashlib.sha256(snapshot).hexdigest() == digest
