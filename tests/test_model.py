"""Similarity construction, shrinkage, and the baselines."""

import numpy as np
import pytest

from dataclasses import replace

from recommendation_engine.data import build_matrix
from recommendation_engine.model import (
    Hybrid,
    ItemBasedCF,
    MostPopular,
    RandomRecommender,
    build_recommender,
)


@pytest.fixture
def fitted(toy_interactions, config):
    matrix, user_index, item_index = build_matrix(toy_interactions, config)
    relaxed = replace(config, model=replace(config.model, min_co_ratings=1, shrinkage=0.0))
    return ItemBasedCF(relaxed).fit(matrix, item_index), matrix, item_index


def test_similarity_recovers_the_cluster_structure(fitted):
    model, _, item_index = fitted
    similarity = model.similarity
    within = similarity[item_index[0], item_index[1]]
    across = similarity[item_index[0], item_index[3]]
    assert within > across


def test_self_similarity_is_zeroed(fitted):
    model, _, _ = fitted
    assert np.allclose(np.diag(model.similarity), 0.0)


def test_similarity_is_symmetric(fitted):
    model, _, _ = fitted
    np.testing.assert_allclose(model.similarity, model.similarity.T, atol=1e-6)


def test_shrinkage_penalises_thinly_supported_pairs(toy_interactions, config):
    """The control against similarity built from coincidence.

    Two obscure items rated by the same handful of people show a raw cosine
    near 1.0. Untreated, those spurious pairs dominate every neighbourhood they
    appear in, because nothing legitimate reaches similarity 1.0.
    """
    matrix, _, item_index = build_matrix(toy_interactions, config)

    unshrunk = ItemBasedCF(
        replace(config, model=replace(config.model, shrinkage=0.0, min_co_ratings=1))
    ).fit(matrix, item_index)
    shrunk = ItemBasedCF(
        replace(config, model=replace(config.model, shrinkage=50.0, min_co_ratings=1))
    ).fit(matrix, item_index)

    assert np.abs(shrunk.similarity).max() < np.abs(unshrunk.similarity).max()


def test_co_rating_floor_zeroes_unsupported_pairs(toy_interactions, config):
    matrix, _, item_index = build_matrix(toy_interactions, config)
    strict = ItemBasedCF(
        replace(config, model=replace(config.model, min_co_ratings=100))
    ).fit(matrix, item_index)
    assert np.allclose(strict.similarity, 0.0)


def test_recommendations_exclude_items_already_seen(fitted):
    model, matrix, _ = fitted
    user_ratings = matrix[0]
    recommended = model.recommend(user_ratings, k=2, exclude_seen=True)
    assert len(recommended) > 0
    assert not any(user_ratings[i] > 0 for i in recommended)


def test_recommendation_list_is_short_rather_than_padded_with_seen_items(fitted):
    """A heavy user near the end of a small catalogue is who a discovery surface
    fails first. Padding the carousel hides that behind a full-looking list."""
    model, matrix, _ = fitted
    user_ratings = matrix[0]
    unseen = int((user_ratings == 0).sum())
    recommended = model.recommend(user_ratings, k=unseen + 5, exclude_seen=True)
    assert len(recommended) <= unseen
    assert not any(user_ratings[i] > 0 for i in recommended)


def test_most_popular_ranks_by_interaction_count(toy_interactions, config):
    matrix, _, item_index = build_matrix(toy_interactions, config)
    matrix[:, 0] = 5  # item 0 now rated by everyone
    popular = MostPopular(config).fit(matrix, item_index)
    assert popular.ranking[0] == 0


def test_random_recommender_returns_k_distinct_unseen_items(toy_interactions, config):
    matrix, _, item_index = build_matrix(toy_interactions, config)
    recommender = RandomRecommender(config).fit(matrix, item_index)
    recommended = recommender.recommend(matrix[0], k=3, exclude_seen=True)
    assert len(set(recommended)) == len(recommended)
    assert not any(matrix[0][i] > 0 for i in recommended)


def test_hybrid_at_alpha_one_matches_popularity_ordering(toy_interactions, config):
    """Rank-normalisation is what makes alpha meaningful.

    Raw CF affinity is a rating average around 0-5 and raw popularity is a count
    in the hundreds. Blended on their native scales, popularity would dominate at
    every alpha except approximately zero.
    """
    matrix, _, item_index = build_matrix(toy_interactions, config)
    matrix[:, 0] = 5
    hybrid = Hybrid(config, alpha=1.0).fit(matrix, item_index)
    unseen = np.zeros(matrix.shape[1], dtype=np.float32)
    assert hybrid.recommend(unseen, k=1, exclude_seen=False)[0] == 0


def test_unfitted_models_refuse_to_recommend(config):
    empty = np.zeros(5, dtype=np.float32)
    for cls in (ItemBasedCF, MostPopular, Hybrid):
        with pytest.raises(RuntimeError, match="before fit"):
            cls(config).recommend(empty, k=3)


def test_unknown_recommender_is_rejected(config):
    with pytest.raises(ValueError, match="Unknown recommender"):
        build_recommender(config, "matrix_factorisation")
