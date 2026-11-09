"""Tests for chronological experiment configurations."""

import pytest

from credit_risk.experiments import EXPERIMENTS, get_experiment


def test_experiment_names_are_unique():
    names = [experiment.name for experiment in EXPERIMENTS]

    assert len(names) == 4
    assert len(names) == len(set(names))


def test_experiment_combinations():
    combinations = {
        (experiment.feature_set, experiment.class_weight) for experiment in EXPERIMENTS
    }

    assert combinations == {
        ("baseline", None),
        ("baseline", "balanced"),
        ("expanded", None),
        ("expanded", "balanced"),
    }


def test_get_experiment():
    experiment = get_experiment("expanded_balanced")

    assert experiment.feature_set == "expanded"
    assert experiment.class_weight == "balanced"
    assert experiment.random_state == 42


def test_unknown_experiment():
    with pytest.raises(ValueError, match="Unknown experiment"):
        get_experiment("not_registered")
