import random


def make_rng(seed: int) -> random.Random:
    """Return an independent random generator for one simulation run.

    The seed must be an explicit int: None would silently pull OS entropy
    and make the run unrepeatable.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    return random.Random(seed)
