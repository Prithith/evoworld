from dataclasses import dataclass


@dataclass
class Organism:
    """One reactive organism: where it is and how much energy it has."""

    id: int
    x: int
    y: int
    energy: float
