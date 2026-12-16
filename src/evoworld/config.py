import math
from dataclasses import asdict, dataclass


def _check_int(name: str, value: object, minimum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _check_number(
    name: str, value: object, minimum: float, *, allow_equal: bool
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if value < minimum or (value == minimum and not allow_equal):
        relation = ">=" if allow_equal else ">"
        raise ValueError(f"{name} must be {relation} {minimum}, got {value}")


@dataclass(frozen=True)
class WorldConfig:
    """All parameters of one simulation run. Immutable and validated."""

    seed: int
    grid_size: int = 30
    food_cap: float = 5.0
    regrowth_rate: float = 0.05
    initial_organisms: int = 100
    initial_energy: float = 10.0
    move_cost: float = 0.5
    metabolism_cost: float = 0.2
    vision_radius: int = 3  # vision of the founding organisms
    vision_max: int = 8  # upper bound for evolved vision
    food_threshold: float = 1.0
    reproduction_threshold: float = 20.0
    reproduction_cost: float = 12.0
    offspring_energy: float = 10.0
    mutation_rate: float = 0.1
    vision_cost: float = 0.0

    def __post_init__(self) -> None:
        _check_int("seed", self.seed)
        _check_int("grid_size", self.grid_size, minimum=2)
        _check_number("food_cap", self.food_cap, 0, allow_equal=False)
        _check_number("regrowth_rate", self.regrowth_rate, 0, allow_equal=True)
        _check_int("initial_organisms", self.initial_organisms, minimum=0)
        _check_number("initial_energy", self.initial_energy, 0, allow_equal=False)
        _check_number("move_cost", self.move_cost, 0, allow_equal=True)
        _check_number("metabolism_cost", self.metabolism_cost, 0, allow_equal=True)
        _check_int("vision_radius", self.vision_radius, minimum=0)
        _check_number("food_threshold", self.food_threshold, 0, allow_equal=True)
        _check_number(
            "reproduction_threshold", self.reproduction_threshold, 0, allow_equal=False
        )
        _check_number("reproduction_cost", self.reproduction_cost, 0, allow_equal=False)
        _check_number("offspring_energy", self.offspring_energy, 0, allow_equal=False)
        _check_int("vision_max", self.vision_max, minimum=0)
        if self.vision_radius > self.vision_max:
            raise ValueError(
                f"vision_radius must be <= vision_max, got vision_radius="
                f"{self.vision_radius}, vision_max={self.vision_max}"
            )
        if 2 * self.vision_max >= self.grid_size:
            raise ValueError(
                "vision_max must be less than half of grid_size so the vision "
                f"window never wraps onto itself, got vision_max={self.vision_max}, "
                f"grid_size={self.grid_size}"
            )
        _check_number("mutation_rate", self.mutation_rate, 0, allow_equal=True)
        if self.mutation_rate > 1:
            raise ValueError(f"mutation_rate must be <= 1, got {self.mutation_rate}")
        _check_number("vision_cost", self.vision_cost, 0, allow_equal=True)
        if self.reproduction_cost < self.offspring_energy:
            raise ValueError(
                "reproduction_cost must be >= offspring_energy: reproduction "
                "may not create energy, got reproduction_cost="
                f"{self.reproduction_cost}, offspring_energy={self.offspring_energy}"
            )
        if self.reproduction_threshold <= self.reproduction_cost:
            raise ValueError(
                "reproduction_threshold must be > reproduction_cost so a parent "
                f"survives reproducing, got {self.reproduction_threshold} <= "
                f"{self.reproduction_cost}"
            )

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)
