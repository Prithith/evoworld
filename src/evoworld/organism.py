from dataclasses import dataclass, field


@dataclass
class Organism:
    """One organism: position, energy, inherited traits, and lifetime state.

    Inherited: `vision` and (neural mind) `genome`. Learned during its own life and
    never inherited: `memory`, `values` (learner minds) and `q` (Q-learner). See
    docs/model_spec.md: two timescales.
    """

    id: int
    x: int
    y: int
    energy: float
    vision: int
    memory: list[tuple[int, int]] = field(default_factory=list)  # remembered food sites
    values: list[float] = field(default_factory=list)  # learned value per region
    genome: list[float] = field(default_factory=list)  # neural network weights
    q: list[list[float]] = field(default_factory=list)  # Q-table: region x action
