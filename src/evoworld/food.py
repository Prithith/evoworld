from functools import cache

from evoworld.config import WorldConfig


@cache
def window_offsets(radius: int) -> tuple[tuple[int, int, int], ...]:
    """Cells of a Manhattan-radius diamond as (dx, dy, distance), nearest first.

    The sort is stable, so cells at equal distance stay in row-major order. That
    order is part of the model: ties are broken by the seeded RNG choosing from
    a list built in this order.
    """
    cells = [
        (dx, dy, abs(dx) + abs(dy))
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if abs(dx) + abs(dy) <= radius
    ]
    cells.sort(key=lambda cell: cell[2])
    return tuple(cells)


class FoodGrid:
    """A square grid of food amounts that wraps around at the edges.

    Coordinates are (x, y): x is the column and y is the row.
    """

    def __init__(self, config: WorldConfig) -> None:
        self._size = config.grid_size
        self._food_cap = config.food_cap
        self._regrowth_rate = config.regrowth_rate
        self._cells: list[list[float]] = [
            [self._food_cap] * self._size for _ in range(self._size)
        ]
        # None: every cell regrows. Otherwise only cells marked True regrow.
        self._fertile: list[list[bool]] | None = None

    @property
    def size(self) -> int:
        return self._size

    def wrap(self, x: int, y: int) -> tuple[int, int]:
        return x % self._size, y % self._size

    def food_at(self, x: int, y: int) -> float:
        x, y = self.wrap(x, y)
        return self._cells[y][x]

    def take(self, x: int, y: int) -> float:
        """Remove and return all food on a cell."""
        x, y = self.wrap(x, y)
        amount = self._cells[y][x]
        self._cells[y][x] = 0.0
        return amount

    def set_fertile(self, cells: set[tuple[int, int]]) -> None:
        """Only the given (x, y) cells regrow from now on."""
        self._fertile = [
            [(x, y) in cells for x in range(self._size)] for y in range(self._size)
        ]

    def clear_unfertile(self) -> None:
        """Remove all food from cells that do not regrow."""
        if self._fertile is None:
            return
        for row, mask in zip(self._cells, self._fertile, strict=True):
            for x in range(self._size):
                if not mask[x]:
                    row[x] = 0.0

    def fertile_snapshot(self) -> list[list[bool]] | None:
        if self._fertile is None:
            return None
        return [list(row) for row in self._fertile]

    def regrow(self) -> None:
        if self._fertile is None:
            for row in self._cells:
                for x, amount in enumerate(row):
                    row[x] = min(self._food_cap, amount + self._regrowth_rate)
            return
        for row, mask in zip(self._cells, self._fertile, strict=True):
            for x, amount in enumerate(row):
                if mask[x]:
                    row[x] = min(self._food_cap, amount + self._regrowth_rate)

    def nearest_food(
        self, x: int, y: int, radius: int, threshold: float
    ) -> list[tuple[int, int]]:
        """Offsets (dx, dy) of all nearest cells holding food within the radius.

        A cell counts as food if it holds more than 0 and at least `threshold`.
        Returns [] if no such cell is visible. Stops scanning at the first
        distance that has food, since nothing farther can be nearer.
        """
        cells = self._cells
        size = self._size
        found: list[tuple[int, int]] = []
        best = 0
        for dx, dy, dist in window_offsets(radius):
            if found and dist > best:
                break
            amount = cells[(y + dy) % size][(x + dx) % size]
            if amount > 0 and amount >= threshold:
                found.append((dx, dy))
                best = dist
        return found

    def total_food(self) -> float:
        return sum(sum(row) for row in self._cells)

    def snapshot(self) -> list[list[float]]:
        """A copy of the food values as plain data, safe for viewers to keep."""
        return [list(row) for row in self._cells]
