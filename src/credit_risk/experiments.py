"""Configuration for chronological credit-risk experiments."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for a reproducible model experiment."""

    name: str
    feature_set: str
    class_weight: str | None
    random_state: int = 42


EXPERIMENTS = (
    ExperimentConfig(
        name="baseline_unweighted",
        feature_set="baseline",
        class_weight=None,
    ),
    ExperimentConfig(
        name="baseline_balanced",
        feature_set="baseline",
        class_weight="balanced",
    ),
    ExperimentConfig(
        name="expanded_unweighted",
        feature_set="expanded",
        class_weight=None,
    ),
    ExperimentConfig(
        name="expanded_balanced",
        feature_set="expanded",
        class_weight="balanced",
    ),
)


def get_experiment(name: str) -> ExperimentConfig:
    """Return a registered experiment configuration."""
    for experiment in EXPERIMENTS:
        if experiment.name == name:
            return experiment

    raise ValueError(f"Unknown experiment: {name}")
