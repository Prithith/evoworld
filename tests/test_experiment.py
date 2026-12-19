import csv
import json

import pytest

from evoworld.experiment import (
    Experiment,
    bootstrap_ci,
    paired_difference,
    run_experiment,
    summarize,
)

SMALL = {
    "grid_size": 12,
    "vision_radius": 2,
    "vision_max": 3,
    "initial_organisms": 20,
}


def tiny_experiment():
    return Experiment(
        name="tiny",
        conditions={"free": dict(SMALL), "costly": {**SMALL, "vision_cost": 0.1}},
        seeds=(1, 2, 3),
        ticks=40,
        measure_from=20,
    )


def test_bootstrap_interval_brackets_the_mean_and_is_reproducible():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    low, high = bootstrap_ci(values)
    assert low < 3.5 < high
    assert (low, high) == bootstrap_ci(values)


def test_bootstrap_interval_of_identical_values_is_a_single_point():
    assert bootstrap_ci([2.5, 2.5, 2.5]) == (2.5, 2.5)


def test_parallel_results_equal_serial_results_and_files_are_written(tmp_path):
    serial = run_experiment(tiny_experiment(), tmp_path / "serial", workers=1)
    parallel = run_experiment(tiny_experiment(), tmp_path / "parallel", workers=2)
    assert serial == parallel
    assert len(serial) == 6  # 2 conditions x 3 seeds

    with (tmp_path / "serial" / "results.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 6
    manifest = json.loads((tmp_path / "serial" / "manifest.json").read_text())
    assert manifest["seeds"] == [1, 2, 3]
    assert manifest["conditions"]["costly"]["vision_cost"] == 0.1


def test_summary_counts_extinct_runs_instead_of_averaging_them():
    rows = [
        {"condition": "a", "seed": 1, "extinct": 0, "mean_vision": 2.0},
        {"condition": "a", "seed": 2, "extinct": 1, "mean_vision": float("nan")},
    ]
    (entry,) = summarize(rows, "mean_vision")
    assert (entry["runs"], entry["extinct"], entry["mean"]) == (2, 1, 2.0)
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_summary_can_count_extinct_runs_as_zero_population():
    rows = [
        {"condition": "a", "seed": 1, "extinct": 0, "mean_population": 40.0},
        {"condition": "a", "seed": 2, "extinct": 1, "mean_population": 0.0},
    ]
    (entry,) = summarize(rows, "mean_population", include_extinct=True)
    assert entry["mean"] == 20.0


def test_paired_difference_removes_world_to_world_variation():
    rows = []
    for seed, base in enumerate([10.0, 50.0, 90.0], start=1):  # very different worlds
        rows.append({"condition": "a", "seed": seed, "mean_population": base + 2.0})
        rows.append({"condition": "b", "seed": seed, "mean_population": base})
    assert paired_difference(rows, "a", "b", "mean_population") == (2.0, 2.0, 2.0)
