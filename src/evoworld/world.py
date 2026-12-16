import math

from evoworld.behavior import NEIGHBOURS, choose_move
from evoworld.config import WorldConfig
from evoworld.food import FoodGrid
from evoworld.organism import Organism
from evoworld.rng import make_rng


class World:
    """The simulation: food grid, organisms, one seeded RNG, a tick counter."""

    def __init__(
        self, config: WorldConfig, organisms: list[Organism] | None = None
    ) -> None:
        self.config = config
        self.rng = make_rng(config.seed)
        self.grid = FoodGrid(config)
        self.tick = 0
        if organisms is None:
            size = config.grid_size
            organisms = [
                Organism(
                    id=i,
                    x=self.rng.randrange(size),
                    y=self.rng.randrange(size),
                    energy=config.initial_energy,
                    vision=config.vision_radius,
                )
                for i in range(config.initial_organisms)
            ]
        self.organisms: list[Organism] = list(organisms)
        self._next_id = max((o.id for o in self.organisms), default=-1) + 1
        self.births = 0  # births and deaths during the most recent tick
        self.deaths = 0

    def step(self) -> None:
        """Advance one tick, following docs/model_spec.md."""
        cfg = self.config
        order = list(self.organisms)
        self.rng.shuffle(order)
        newborns: list[Organism] = []
        for org in order:
            dx, dy = choose_move(
                self.grid, org.x, org.y, org.vision, cfg.food_threshold, self.rng
            )
            if (dx, dy) != (0, 0):
                org.x, org.y = self.grid.wrap(org.x + dx, org.y + dy)
                org.energy -= cfg.move_cost
            org.energy += self.grid.take(org.x, org.y)
            org.energy -= cfg.metabolism_cost + cfg.vision_cost * org.vision
            if org.energy >= cfg.reproduction_threshold:
                org.energy -= cfg.reproduction_cost
                dx, dy = self.rng.choice(NEIGHBOURS)
                cx, cy = self.grid.wrap(org.x + dx, org.y + dy)
                child_vision = self._mutate_vision(org.vision)
                newborns.append(
                    Organism(self._next_id, cx, cy, cfg.offspring_energy, child_vision)
                )
                self._next_id += 1
        survivors = [o for o in self.organisms if o.energy > 0]
        self.deaths = len(self.organisms) - len(survivors)
        self.births = len(newborns)
        self.organisms = survivors + newborns
        self.grid.regrow()
        self.tick += 1

    def _mutate_vision(self, vision: int) -> int:
        """Inherit vision; with probability mutation_rate change it by +-1."""
        cfg = self.config
        if self.rng.random() >= cfg.mutation_rate:
            return vision
        mutated = vision + self.rng.choice((-1, 1))
        return min(cfg.vision_max, max(0, mutated))

    def run(self, ticks: int) -> None:
        for _ in range(ticks):
            self.step()

    def stats(self) -> dict[str, float]:
        """Per-tick statistics. Means are NaN when the population is extinct."""
        n = len(self.organisms)
        mean_energy = sum(o.energy for o in self.organisms) / n if n else math.nan
        mean_vision = sum(o.vision for o in self.organisms) / n if n else math.nan
        return {
            "tick": self.tick,
            "population": n,
            "mean_energy": mean_energy,
            "mean_vision": mean_vision,
            "total_food": self.grid.total_food(),
            "births": self.births,
            "deaths": self.deaths,
        }

    def snapshot(self) -> dict[str, object]:
        """The whole world as plain, JSON-serialisable data (for viewers)."""
        return {
            "tick": self.tick,
            "food": self.grid.snapshot(),
            "organisms": [
                {
                    "id": o.id,
                    "x": o.x,
                    "y": o.y,
                    "energy": o.energy,
                    "vision": o.vision,
                }
                for o in self.organisms
            ],
        }
