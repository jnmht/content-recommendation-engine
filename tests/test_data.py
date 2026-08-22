"""Split policy and interaction filtering."""

import numpy as np
import pandas as pd
import pytest

from recommendation_engine.data import build_matrix, positives, temporal_split


def test_temporal_split_never_puts_the_future_in_training(toy_interactions, config):
    """The leakage control.

    A recommender predicts the future from the past. A random split hands the
    model interactions that happened AFTER the ones it is scored on.
    """
    train, validation, test = temporal_split(toy_interactions, config)
    assert train["timestamp"].max() <= validation["timestamp"].min()
    assert validation["timestamp"].max() <= test["timestamp"].min()


def test_temporal_split_is_exhaustive(toy_interactions, config):
    train, validation, test = temporal_split(toy_interactions, config)
    assert len(train) + len(validation) + len(test) == len(toy_interactions)


def test_unsupported_split_mode_is_rejected(toy_interactions, config):
    from dataclasses import replace

    broken = replace(config, split=replace(config.split, mode="random"))
    with pytest.raises(ValueError, match="Unsupported split mode"):
        temporal_split(toy_interactions, broken)


def test_matrix_places_ratings_at_the_right_coordinates(toy_interactions, config):
    matrix, user_index, item_index = build_matrix(toy_interactions, config)
    assert matrix.shape == (12, 6)
    # Every stored rating lands at its own (user, item) coordinate.
    for row in toy_interactions.itertuples():
        assert matrix[user_index[row.user_id], item_index[row.item_id]] == row.rating
    # Everything else is an unobserved zero, not a rating of zero.
    assert (matrix == 0).sum() == matrix.size - len(toy_interactions)


def test_positives_uses_the_rating_threshold(config):
    frame = pd.DataFrame({
        "user_id": [1, 1, 1], "item_id": [10, 11, 12],
        "rating": [5, 4, 2], "timestamp": [1, 2, 3],
    })
    result = positives(frame, config)
    # A two-star rating means the user saw the item and disliked it. That is
    # information about the user, not a recommendation target.
    assert result[1] == {10, 11}
