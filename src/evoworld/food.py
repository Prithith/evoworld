from evoworld.config import WorldConfig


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

    def regrow(self) -> None:
        for row in self._cells:
            for x, amount in enumerate(row):
                row[x] = min(self._food_cap, amount + self._regrowth_rate)

    def total_food(self) -> float:
        return sum(sum(row) for row in self._cells)

    def snapshot(self) -> list[list[float]]:
        """A copy of the food values as plain data, safe for viewers to keep."""
        return [list(row) for row in self._cells]
