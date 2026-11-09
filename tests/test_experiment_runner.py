"""Tests for chronological experiment model construction."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.experiment_runner import make_model
from credit_risk.experiments import EXPERIMENTS


def test_all_experiment_models_are_unfitted_pipelines():
    for config in EXPERIMENTS:
        model = make_model(config)

        assert isinstance(model, Pipeline)
        assert "preprocessing" in model.named_steps
        assert "classifier" in model.named_steps
        assert not hasattr(model.named_steps["classifier"], "coef_")

        classifier = model.named_steps["classifier"]
        assert classifier.class_weight == config.class_weight
        assert classifier.random_state == config.random_state


def test_baseline_uses_standard_scaler():
    config = next(item for item in EXPERIMENTS if item.name == "baseline_unweighted")

    model = make_model(config)

    assert isinstance(
        model.named_steps["preprocessing"],
        StandardScaler,
    )


def test_expanded_uses_integrated_preprocessing():
    config = next(item for item in EXPERIMENTS if item.name == "expanded_unweighted")

    model = make_model(config)
    preprocessing = model.named_steps["preprocessing"]

    assert isinstance(preprocessing, Pipeline)
    assert "categorical_conversion" in preprocessing.named_steps
    assert "preprocessing" in preprocessing.named_steps
