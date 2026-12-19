import math
from dataclasses import asdict, dataclass


def _check_int(name: str, value: object, minimum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


REGION_MINDS = ("learner", "learner2", "qlearner")
MINDS = ("reactive", "memory", "learner", "learner2", "neural", "qlearner")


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
    # Environment: 0 patches means food regrows everywhere (Stages 1-4).
    patch_count: int = 0
    patch_size: int = 8
    change_interval: int = 0  # ticks between patch relocations; 0 = never move
    change_start: int = 0  # patches stay put until this tick (a stable warm-up)
    # Minds: "reactive", "memory" (remembers food sites), "learner" (learns where
    # food is, by region, from reward) or "learner2" (the same with optimistic
    # starts, forgetting and nearest-first ties; see docs/preregistration_learner2.md).
    mind: str = "reactive"
    memory_capacity: int = 5
    memory_cost: float = 0.0  # energy per memory slot per tick
    learning_cost: float = 0.0  # energy per tick
    learning_rate: float = 0.2
    exploration_rate: float = 0.1
    region_size: int = 5
    learning_optimism: float = 1.0  # learner2: starting value of every region
    forget_rate: float = 0.02  # learner2: drift of unvisited regions to optimism
    # Neuroevolution ("neural" mind): a small feedforward network, weights evolve.
    hidden_neurons: int = 4
    neuron_cost: float = 0.0  # energy per hidden neuron per tick
    weight_mutation_rate: float = 0.1  # chance each weight mutates at birth
    weight_mutation_sigma: float = 0.2  # size (std dev) of a weight mutation
    # Q-learning ("qlearner" mind), tabular, state = region.
    discount: float = 0.9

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
        _check_int("patch_count", self.patch_count, minimum=0)
        _check_int("patch_size", self.patch_size, minimum=1)
        _check_int("change_interval", self.change_interval, minimum=0)
        _check_int("change_start", self.change_start, minimum=0)
        if not isinstance(self.mind, str):
            raise TypeError(f"mind must be a str, got {type(self.mind).__name__}")
        if self.mind not in MINDS:
            raise ValueError(f"mind must be one of {MINDS}, got {self.mind!r}")
        _check_int("memory_capacity", self.memory_capacity, minimum=1)
        _check_number("memory_cost", self.memory_cost, 0, allow_equal=True)
        _check_number("learning_cost", self.learning_cost, 0, allow_equal=True)
        _check_number("learning_rate", self.learning_rate, 0, allow_equal=False)
        _check_number("exploration_rate", self.exploration_rate, 0, allow_equal=True)
        _check_int("region_size", self.region_size, minimum=1)
        _check_number("learning_optimism", self.learning_optimism, 0, allow_equal=True)
        _check_number("forget_rate", self.forget_rate, 0, allow_equal=True)
        _check_int("hidden_neurons", self.hidden_neurons, minimum=0)
        _check_number("neuron_cost", self.neuron_cost, 0, allow_equal=True)
        _check_number(
            "weight_mutation_rate", self.weight_mutation_rate, 0, allow_equal=True
        )
        _check_number(
            "weight_mutation_sigma", self.weight_mutation_sigma, 0, allow_equal=True
        )
        _check_number("discount", self.discount, 0, allow_equal=True)
        for name in (
            "learning_rate",
            "exploration_rate",
            "forget_rate",
            "weight_mutation_rate",
        ):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be <= 1, got {getattr(self, name)}")
        # These sizes only matter when the feature that uses them is switched on.
        if self.patch_count > 0 and self.patch_size > self.grid_size:
            raise ValueError(f"patch_size must be <= grid_size, got {self.patch_size}")
        if self.mind in REGION_MINDS and self.region_size > self.grid_size:
            raise ValueError(
                f"region_size must be <= grid_size, got {self.region_size}"
            )
        if self.discount >= 1:
            raise ValueError(f"discount must be < 1, got {self.discount}")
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

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)
