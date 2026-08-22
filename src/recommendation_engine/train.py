"""Training and comparison entry point.

    python -m recommendation_engine.train --config config/default.yaml
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np

from .config import Config, load_config
from .data import build_matrix, load_interactions, positives, temporal_split
from .evaluate import evaluate
from .model import build_recommender

LOGGER = logging.getLogger(__name__)

ARMS = ["item_cf", "hybrid", "most_popular", "random"]


def train(config: Config, arms: list[str] | None = None, open_sealed_split: bool = False):
    """Fit every arm on the training window and score them identically."""
    frame = load_interactions(config)
    train_frame, validation_frame, test_frame = temporal_split(frame, config)

    if open_sealed_split:
        LOGGER.warning(
            "Opening the SEALED split. Gate C action: these numbers go on the model "
            "card and the split is not reused for iteration."
        )
        evaluation_frame, split_name = test_frame, "test (sealed)"
    else:
        evaluation_frame, split_name = validation_frame, "validation"

    matrix, user_index, item_index = build_matrix(train_frame, config)
    targets = positives(evaluation_frame, config)

    results = {}
    for arm in arms or ARMS:
        recommender = build_recommender(config, arm).fit(matrix, item_index)
        results[arm] = evaluate(
            recommender, matrix, user_index, item_index, targets, config
        )

    k = config.evaluation.k
    ranked = sorted(results.items(), key=lambda item: -item[1][f"ndcg@{k}"])
    report = {
        "split": split_name,
        "training_interactions": int(len(train_frame)),
        "evaluation_interactions": int(len(evaluation_frame)),
        "catalogue_size": int(matrix.shape[1]),
        "results": results,
        "ranking_by_ndcg": [{"arm": name, f"ndcg@{k}": r[f"ndcg@{k}"]} for name, r in ranked],
        "winner_by_ndcg": ranked[0][0],
    }

    if "item_cf" in results and "most_popular" in results:
        cf, popular = results["item_cf"], results["most_popular"]
        report["cf_vs_popular"] = {
            "ndcg_lift": cf[f"ndcg@{k}"] - popular[f"ndcg@{k}"],
            "coverage_ratio": cf["catalogue_coverage"] / max(popular["catalogue_coverage"], 1e-9),
            "novelty_gain_bits": cf["mean_novelty_bits"] - popular["mean_novelty_bits"],
            "beats_popular_on_ndcg": cf[f"ndcg@{k}"] > popular[f"ndcg@{k}"],
        }
        LOGGER.info(
            "Item CF vs most-popular — NDCG %+.4f | coverage %.1fx | novelty %+.2f bits",
            report["cf_vs_popular"]["ndcg_lift"],
            report["cf_vs_popular"]["coverage_ratio"],
            report["cf_vs_popular"]["novelty_gain_bits"],
        )

    destination = config.resolve(
        config.paths.gate_c_file if open_sealed_split else config.paths.metrics_file
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Wrote report to %s", destination)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare recommenders.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--open-sealed-split", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s | %(message)s"
    )
    train(load_config(args.config), args.arms, args.open_sealed_split)


if __name__ == "__main__":
    main()
