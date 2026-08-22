"""Typed configuration loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataConfig:
    interactions_path: str = "data/raw/interactions.tsv"
    catalogue_path: str = "data/raw/catalogue.csv"
    user_column: str = "user_id"
    item_column: str = "item_id"
    rating_column: str = "rating"
    timestamp_column: str = "timestamp"
    # Interactions at or above this rating count as a positive signal for
    # ranking evaluation. Below it, the user saw the item and did not like it —
    # which is information, but not a recommendation target.
    positive_threshold: int = 4
    min_user_interactions: int = 5
    min_item_interactions: int = 5


@dataclass(frozen=True)
class SplitConfig:
    """Temporal split.

    A recommender is always used to predict the future from the past. A random
    split hands the model interactions that happened *after* the ones it is
    scored on, which is target leakage in its purest form and inflates every
    metric.
    """

    mode: str = "temporal"
    test_fraction: float = 0.20
    validation_fraction: float = 0.10


@dataclass(frozen=True)
class ModelConfig:
    """Item-based collaborative filtering."""

    similarity: str = "cosine"
    # Shrinkage toward zero for item pairs with few co-raters. Without it, two
    # obscure items rated by the same three people show a similarity of 1.0 and
    # dominate every neighbourhood they appear in.
    shrinkage: float = 25.0
    min_co_ratings: int = 5
    neighbourhood_size: int = 50
    mean_centre: bool = True
    # Hybrid blend weight on popularity. A product decision, not a
    # hyperparameter: tuning it to maximise NDCG returns the most-popular list,
    # and tuning it to maximise coverage returns noise.
    popularity_weight: float = 0.5


@dataclass(frozen=True)
class EvaluationConfig:
    k: int = 10
    # Items a user has already interacted with are removed from their
    # recommendations. Leaving them in inflates every metric and produces a
    # product that recommends what you just watched.
    exclude_seen: bool = True
    min_test_positives: int = 1


@dataclass(frozen=True)
class PathsConfig:
    model_dir: str = "models"
    model_file: str = "item_similarity.npz"
    metrics_file: str = "reports/metrics.json"
    gate_c_file: str = "reports/gate_c.json"
    figures_dir: str = "reports/figures"


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    def resolve(self, relative: str) -> Path:
        return PROJECT_ROOT / relative


def load_config(path: str | Path = "config/default.yaml") -> Config:
    """Load configuration from YAML. Unknown keys raise rather than being ignored."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        return Config()

    with config_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    sections = {
        "data": DataConfig,
        "split": SplitConfig,
        "model": ModelConfig,
        "evaluation": EvaluationConfig,
        "paths": PathsConfig,
    }
    unknown = set(raw) - set(sections)
    if unknown:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")

    built: dict[str, Any] = {}
    for name, cls in sections.items():
        values = raw.get(name) or {}
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        bad = set(values) - allowed
        if bad:
            raise ValueError(f"Unknown keys in '{name}': {sorted(bad)}")
        built[name] = cls(**values)
    return Config(**built)
