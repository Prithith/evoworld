import pytest

from evoworld.rng import make_rng


def test_same_seed_gives_same_sequence():
    a, b = make_rng(42), make_rng(42)
    assert [a.random() for _ in range(100)] == [b.random() for _ in range(100)]


def test_different_seeds_give_different_sequences():
    a, b = make_rng(42), make_rng(43)
    assert [a.random() for _ in range(100)] != [b.random() for _ in range(100)]


def test_generators_are_independent():
    a, b = make_rng(1), make_rng(1)
    for _ in range(10):
        a.random()  # advancing a must not affect b
    assert b.random() == make_rng(1).random()


@pytest.mark.parametrize("bad_seed", [None, "42", 1.5, True])
def test_non_int_seed_is_rejected(bad_seed):
    with pytest.raises(TypeError):
        make_rng(bad_seed)


def test_seed_42_matches_pinned_value():
    # Recorded from a known-good run; guards against seeding being skipped.
    assert make_rng(42).random() == 0.6394267984578837
