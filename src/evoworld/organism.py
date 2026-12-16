from dataclasses import dataclass, field


@dataclass
class Organism:
    """One organism: position, energy, inherited vision, and its lifetime state.

    `memory` and `values` are learned during the organism's own life and are never
    inherited (see docs/model_spec.md: two timescales).
    """

    id: int
    x: int
    y: int
    energy: float
    vision: int
    memory: list[tuple[int, int]] = field(default_factory=list)  # remembered food sites
    values: list[float] = field(default_factory=list)  # learned value per region
