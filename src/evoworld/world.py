import math

from evoworld.behavior import NEIGHBOURS
from evoworld.config import WorldConfig
from evoworld.food import FoodGrid
from evoworld.minds import (
    choose_move_for,
    learn_from_tick,
    mind_cost,
    mutate_genome,
    random_genome,
)
from evoworld.organism import Organism
from evoworld.rng import make_rng

# The environment draws from its own stream, so for a given seed every mind
# faces the same sequence of patch positions (paired comparisons).
ENV_STREAM_OFFSET = 1_000_003


class World:
    """The simulation: food grid, organisms, one seeded RNG, a tick counter."""

    def __init__(
        self, config: WorldConfig, organisms: list[Organism] | None = None
    ) -> None:
        self.config = config
        self.rng = make_rng(config.seed)
        self.env_rng = make_rng(config.seed + ENV_STREAM_OFFSET)
        self.grid = FoodGrid(config)
        if config.patch_count > 0:
            self._place_patches()
            self.grid.clear_unfertile()
        self._mind_cost = mind_cost(config)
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
                    genome=self._founder_genome(),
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
            dx, dy = choose_move_for(org, self.grid, cfg, self.rng)
            start = (org.x, org.y)
            if (dx, dy) != (0, 0):
                org.x, org.y = self.grid.wrap(org.x + dx, org.y + dy)
                org.energy -= cfg.move_cost
            eaten = self.grid.take(org.x, org.y)
            org.energy += eaten
            learn_from_tick(org, eaten, cfg, (dx, dy), start)
            org.energy -= (
                cfg.metabolism_cost + cfg.vision_cost * org.vision + self._mind_cost
            )
            if org.energy >= cfg.reproduction_threshold:
                org.energy -= cfg.reproduction_cost
                dx, dy = self.rng.choice(NEIGHBOURS)
                cx, cy = self.grid.wrap(org.x + dx, org.y + dy)
                child_vision = self._mutate_vision(org.vision)
                child_genome = (
                    mutate_genome(org.genome, cfg, self.rng)
                    if cfg.mind == "neural"
                    else []
                )
                newborns.append(
                    Organism(
                        self._next_id,
                        cx,
                        cy,
                        cfg.offspring_energy,
                        child_vision,
                        genome=child_genome,
                    )
                )
                self._next_id += 1
        survivors = [o for o in self.organisms if o.energy > 0]
        self.deaths = len(self.organisms) - len(survivors)
        self.births = len(newborns)
        self.organisms = survivors + newborns
        self.grid.regrow()
        self.tick += 1
        if (
            cfg.patch_count > 0
            and cfg.change_interval > 0
            and self.tick > cfg.change_start
            and self.tick % cfg.change_interval == 0
        ):
            self._place_patches()

    def _founder_genome(self) -> list[float]:
        if self.config.mind != "neural":
            return []
        return random_genome(self.config, self.rng)

    def _place_patches(self) -> None:
        """Choose new fertile patches (squares that wrap around the edges)."""
        cfg = self.config
        size = cfg.grid_size
        cells: set[tuple[int, int]] = set()
        for _ in range(cfg.patch_count):
            px = self.env_rng.randrange(size)
            py = self.env_rng.randrange(size)
            for dy in range(cfg.patch_size):
                for dx in range(cfg.patch_size):
                    cells.add(((px + dx) % size, (py + dy) % size))
        self.grid.set_fertile(cells)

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
            "fertile": self.grid.fertile_snapshot(),
            "organisms": [
                {
                    "id": o.id,
                    "x": o.x,
                    "y": o.y,
                    "energy": o.energy,
                    "vision": o.vision,
                    "memory": [list(site) for site in o.memory],
                    "values": list(o.values),
                }
                for o in self.organisms
            ],
        }
