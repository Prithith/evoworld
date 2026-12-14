import random


def draw(seed):
    rng = random.Random(seed)
    return [rng.randint(0, 9) for _ in range(5)]


print("seed 42:", draw(42))
print("seed 42:", draw(42))
print("seed 43:", draw(43))