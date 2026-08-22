"""Ranking evaluation for an unsupervised recommender.

There is no per-example correctness signal in this problem. Evaluation is
therefore **extrinsic**: does the model rank items the user actually engaged
with, later, above the ones they did not?

And accuracy alone is the wrong objective. A recommender that returns the ten
most popular items every time scores respectably on ranking metrics and adds no
value, because the user already knows those titles. Coverage and novelty are
reported alongside precision for that reason, not as an afterthought.
"""

from __future__ import annotations

import logging

import numpy as np

from .config import Config

LOGGER = logging.getLogger(__name__)


def precision_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    if k == 0:
        return 0.0
    return len(set(recommended[:k]) & relevant) / k


def recall_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    if not relevant:
        return float("nan")
    return len(set(recommended[:k]) & relevant) / len(relevant)


def ndcg_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    """Normalised discounted cumulative gain.

    Rewards putting relevant items near the top rather than merely inside the
    list — which is what matters when a carousel shows five items and a user
    scrolls past the rest.
    """
    gains = [1.0 if item in relevant else 0.0 for item in recommended[:k]]
    dcg = sum(gain / np.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal = sum(1.0 / np.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate(
    recommender,
    train_matrix: np.ndarray,
    user_index: dict[int, int],
    item_index: dict[int, int],
    test_positives: dict[int, set[int]],
    config: Config,
) -> dict[str, object]:
    """Score a recommender across every evaluable user."""
    k = config.evaluation.k
    index_item = {v: k_ for k_, v in item_index.items()}

    precisions, recalls, ndcgs = [], [], []
    recommended_items: set[int] = set()
    novelty_scores = []
    evaluated = skipped_cold_user = skipped_no_target = 0

    popularity = (train_matrix > 0).sum(axis=0)
    total_interactions = max(popularity.sum(), 1)

    for user, relevant_ids in test_positives.items():
        if user not in user_index:
            skipped_cold_user += 1
            continue
        relevant = {item_index[i] for i in relevant_ids if i in item_index}
        if len(relevant) < config.evaluation.min_test_positives:
            skipped_no_target += 1
            continue

        user_ratings = train_matrix[user_index[user]]
        recommended = recommender.recommend(
            user_ratings, k, exclude_seen=config.evaluation.exclude_seen
        )

        precisions.append(precision_at_k(recommended, relevant, k))
        recalls.append(recall_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))
        recommended_items.update(int(i) for i in recommended)

        # Novelty: mean self-information of the recommended items. A list of
        # blockbusters scores near zero.
        for item in recommended:
            share = popularity[item] / total_interactions
            novelty_scores.append(-np.log2(share) if share > 0 else 0.0)

        evaluated += 1

    report = {
        "k": k,
        "users_evaluated": evaluated,
        "users_skipped_cold": skipped_cold_user,
        "users_skipped_no_target": skipped_no_target,
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.nanmean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        # Share of the catalogue the engine ever surfaces. A discovery product
        # that only ever shows 2% of the catalogue is not a discovery product.
        "catalogue_coverage": len(recommended_items) / train_matrix.shape[1],
        "distinct_items_recommended": len(recommended_items),
        "mean_novelty_bits": float(np.mean(novelty_scores)) if novelty_scores else 0.0,
    }

    LOGGER.info(
        "%s — P@%d %.4f | R@%d %.4f | NDCG@%d %.4f | coverage %.1f%% | novelty %.2f bits",
        type(recommender).__name__, k, report[f"precision@{k}"], k, report[f"recall@{k}"],
        k, report[f"ndcg@{k}"], 100 * report["catalogue_coverage"], report["mean_novelty_bits"],
    )
    return report
