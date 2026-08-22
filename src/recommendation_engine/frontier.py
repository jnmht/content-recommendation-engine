"""Sweep the accuracy/discovery frontier.

    python -m recommendation_engine.frontier --config config/default.yaml

`popularity_weight` is a product decision, not a hyperparameter. This module
produces the evidence a product owner needs to choose it: what each increment of
accuracy costs in catalogue coverage.
"""

from __future__ import annotations

import argparse
import json
import logging

from .config import Config, load_config
from .data import build_matrix, load_interactions, positives, temporal_split
from .evaluate import evaluate
from .model import Hybrid

LOGGER = logging.getLogger(__name__)

ALPHAS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)


def sweep(config: Config, alphas=ALPHAS) -> list[dict]:
    frame = load_interactions(config)
    train, validation, _ = temporal_split(frame, config)
    matrix, user_index, item_index = build_matrix(train, config)
    targets = positives(validation, config)
    k = config.evaluation.k

    rows = []
    for alpha in alphas:
        recommender = Hybrid(config, alpha=alpha).fit(matrix, item_index)
        report = evaluate(recommender, matrix, user_index, item_index, targets, config)
        rows.append(
            {
                "alpha": alpha,
                f"precision@{k}": report[f"precision@{k}"],
                f"ndcg@{k}": report[f"ndcg@{k}"],
                "catalogue_coverage": report["catalogue_coverage"],
                "mean_novelty_bits": report["mean_novelty_bits"],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep the alpha frontier.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--out", default="reports/alpha_frontier.json")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s | %(message)s"
    )
    config = load_config(args.config)
    rows = sweep(config)
    destination = config.resolve(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    LOGGER.info("Wrote frontier to %s", destination)


if __name__ == "__main__":
    main()
