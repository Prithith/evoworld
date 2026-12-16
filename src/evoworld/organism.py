from dataclasses import dataclass


@dataclass
class Organism:
    """One reactive organism: where it is, its energy, and its inherited vision."""

    id: int
    x: int
    y: int
    energy: float
    vision: int
