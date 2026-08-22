"""Item-based collaborative filtering and the baselines it must beat."""

from __future__ import annotations

import logging

import numpy as np

from .config import Config

LOGGER = logging.getLogger(__name__)


class ItemBasedCF:
    """Item-item similarity with co-rating shrinkage.

    Two design decisions carry the weight here.

    **Mean centring.** Raw rating vectors conflate "this item is liked" with
    "this user rates generously". Subtracting each user's mean before computing
    similarity measures agreement about *relative* preference, which is what
    similarity is supposed to mean.

    **Shrinkage.** Two obscure items rated by the same three people have a raw
    cosine similarity near 1.0, and that similarity is noise. Shrinking each
    pair toward zero in proportion to how few co-raters support it is the
    difference between a neighbourhood built from evidence and one built from
    coincidence — and untreated, those spurious pairs dominate every
    neighbourhood they appear in, because nothing else reaches similarity 1.0.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.similarity: np.ndarray | None = None
        self.item_index: dict[int, int] = {}
        self.index_item: dict[int, int] = {}
        self.item_popularity: np.ndarray | None = None

    def fit(self, matrix: np.ndarray, item_index: dict[int, int]) -> "ItemBasedCF":
        model = self.config.model
        self.item_index = item_index
        self.index_item = {v: k for k, v in item_index.items()}

        rated = matrix > 0
        self.item_popularity = rated.sum(axis=0).astype(np.float32)

        working = matrix.copy()
        if model.mean_centre:
            user_sums = working.sum(axis=1)
            user_counts = rated.sum(axis=1)
            user_means = np.divide(
                user_sums, user_counts, out=np.zeros_like(user_sums), where=user_counts > 0
            )
            working = np.where(rated, working - user_means[:, None], 0.0)

        norms = np.linalg.norm(working, axis=0)
        # An item whose centred column is all zeros has no variance to correlate
        # against. That happens legitimately: a user who gives every item the
        # same rating contributes nothing once centred, and an item rated only by
        # such users has a zero column. Guarding the norm keeps the division
        # finite; the resulting similarities are zero, which is correct.
        degenerate = norms == 0
        norms = np.where(degenerate, 1.0, norms)
        similarity = (working.T @ working) / np.outer(norms, norms)

        # Co-rating counts drive both the shrinkage and the hard support floor.
        co_ratings = rated.T.astype(np.float32) @ rated.astype(np.float32)
        denominator = co_ratings + model.shrinkage
        shrink = np.divide(
            co_ratings, denominator, out=np.zeros_like(co_ratings), where=denominator > 0
        )
        similarity *= shrink
        similarity[co_ratings < model.min_co_ratings] = 0.0

        # Any residual non-finite value is an item pair with no shared evidence.
        similarity = np.nan_to_num(similarity, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(similarity, 0.0)
        self.similarity = similarity.astype(np.float32)

        if degenerate.any():
            LOGGER.info(
                "%d items have no rating variance after centring and cannot "
                "participate in similarity.",
                int(degenerate.sum()),
            )

        LOGGER.info(
            "Fitted item similarity: %d items, %.2f%% of pairs retained after the "
            "%d co-rating floor",
            similarity.shape[0],
            100 * (similarity != 0).mean(),
            model.min_co_ratings,
        )
        return self

    def score_user(self, user_ratings: np.ndarray) -> np.ndarray:
        """Predicted affinity across the catalogue for one user's rating vector."""
        if self.similarity is None:
            raise RuntimeError("ItemBasedCF used before fit().")

        neighbourhood = self.config.model.neighbourhood_size
        similarity = self.similarity
        if neighbourhood and neighbourhood < similarity.shape[0]:
            # Keep only the strongest neighbours per item. Beyond that, added
            # neighbours contribute noise weighted by a small similarity, which
            # blurs the ranking rather than enriching it.
            cutoff = np.partition(similarity, -neighbourhood, axis=1)[:, -neighbourhood][:, None]
            similarity = np.where(similarity >= cutoff, similarity, 0.0)

        rated = user_ratings > 0
        if not rated.any():
            return np.zeros(similarity.shape[0], dtype=np.float32)

        scores = user_ratings[rated] @ similarity[rated]
        weights = np.abs(similarity[rated]).sum(axis=0)
        return np.divide(scores, weights, out=np.zeros_like(scores), where=weights > 0)

    def recommend(self, user_ratings: np.ndarray, k: int, exclude_seen: bool = True):
        """Top-k item indices for one user.

        Returns fewer than ``k`` when fewer than ``k`` unseen items exist, rather
        than padding the list with items the user has already engaged with. A
        heavy user near the end of a small catalogue is exactly who a discovery
        surface fails first, and padding hides it behind a full-looking carousel.
        """
        scores = self.score_user(user_ratings)
        if exclude_seen:
            scores = np.where(user_ratings > 0, -np.inf, scores)
        ranked = np.argsort(-scores)[:k]
        return ranked[np.isfinite(scores[ranked])]


class MostPopular:
    """Recommend the most-interacted items, personalised only by exclusion.

    The baseline every recommender must beat, and it is far stronger than it
    looks: popularity is a genuine signal, and on ranking metrics a
    most-popular list is notoriously competitive.

    It is also useless as a product. Every user gets the same list of titles
    they already know, which is why coverage and novelty are reported alongside
    precision rather than after it.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.ranking: np.ndarray | None = None

    def fit(self, matrix: np.ndarray, item_index: dict[int, int]) -> "MostPopular":
        self.ranking = np.argsort(-(matrix > 0).sum(axis=0))
        return self

    def recommend(self, user_ratings: np.ndarray, k: int, exclude_seen: bool = True):
        if self.ranking is None:
            raise RuntimeError("MostPopular used before fit().")
        if not exclude_seen:
            return self.ranking[:k]
        return np.array([i for i in self.ranking if user_ratings[i] == 0][:k])


class RandomRecommender:
    """Uniform random selection. The floor below which nothing is useful."""

    def __init__(self, config: Config, seed: int = 42) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.n_items = 0

    def fit(self, matrix: np.ndarray, item_index: dict[int, int]) -> "RandomRecommender":
        self.n_items = matrix.shape[1]
        return self

    def recommend(self, user_ratings: np.ndarray, k: int, exclude_seen: bool = True):
        available = np.flatnonzero(user_ratings == 0) if exclude_seen else np.arange(self.n_items)
        return self.rng.choice(available, size=min(k, len(available)), replace=False)


class Hybrid:
    """Blend collaborative affinity with popularity.

    The measured trade-off this exists to resolve: most-popular beats item CF on
    every ranking metric and surfaces 5% of the catalogue; item CF surfaces 35%
    and ranks worse. Neither is the product.

    Both score vectors are rank-normalised to [0, 1] before blending, rather than
    combined on their raw scales. Raw CF affinity is a weighted rating average of
    roughly 0-5 and raw popularity is a count in the hundreds; blending those
    directly would let popularity dominate at every value of ``alpha`` except
    approximately zero, and the alpha parameter would be measuring nothing.

    ``alpha`` is the accuracy/discovery dial and it is a **product decision**,
    not a hyperparameter to be optimised. Tuning it to maximise NDCG returns the
    most-popular list; tuning it to maximise coverage returns noise. The model
    card records the frontier and the chosen point.
    """

    def __init__(self, config: Config, alpha: float | None = None) -> None:
        self.config = config
        self.alpha = config.model.popularity_weight if alpha is None else alpha
        self.cf = ItemBasedCF(config)
        self.popularity_rank: np.ndarray | None = None

    def fit(self, matrix: np.ndarray, item_index: dict[int, int]) -> "Hybrid":
        self.cf.fit(matrix, item_index)
        popularity = (matrix > 0).sum(axis=0).astype(np.float32)
        self.popularity_rank = _rank_normalise(popularity)
        LOGGER.info("Hybrid blend: alpha=%.2f popularity weight", self.alpha)
        return self

    def recommend(self, user_ratings: np.ndarray, k: int, exclude_seen: bool = True):
        if self.popularity_rank is None:
            raise RuntimeError("Hybrid used before fit().")
        blended = (
            self.alpha * self.popularity_rank
            + (1 - self.alpha) * _rank_normalise(self.cf.score_user(user_ratings))
        )
        if exclude_seen:
            blended = np.where(user_ratings > 0, -np.inf, blended)
        ranked = np.argsort(-blended)[:k]
        return ranked[np.isfinite(blended[ranked])]


def _rank_normalise(scores: np.ndarray) -> np.ndarray:
    """Map scores onto [0, 1] by rank, so two different scales can be blended."""
    order = np.argsort(np.argsort(scores))
    denominator = max(len(scores) - 1, 1)
    return order.astype(np.float32) / denominator


RECOMMENDERS = {
    "item_cf": ItemBasedCF,
    "most_popular": MostPopular,
    "random": RandomRecommender,
    "hybrid": Hybrid,
}


def build_recommender(config: Config, name: str | None = None):
    key = name or "item_cf"
    if key not in RECOMMENDERS:
        raise ValueError(f"Unknown recommender '{key}'. Available: {sorted(RECOMMENDERS)}.")
    return RECOMMENDERS[key](config)
