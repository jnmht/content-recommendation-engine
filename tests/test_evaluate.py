"""Ranking metrics for an unsupervised system."""

import numpy as np
import pytest

from recommendation_engine.evaluate import ndcg_at_k, precision_at_k, recall_at_k


def test_precision_counts_hits_in_the_top_k():
    assert precision_at_k(np.array([1, 2, 3, 4]), {1, 3}, k=4) == 0.5
    assert precision_at_k(np.array([1, 2, 3, 4]), {1, 3}, k=2) == 0.5


def test_recall_is_relative_to_everything_relevant():
    assert recall_at_k(np.array([1, 2]), {1, 3, 5}, k=2) == pytest.approx(1 / 3)


def test_recall_is_undefined_with_no_relevant_items():
    assert np.isnan(recall_at_k(np.array([1, 2]), set(), k=2))


def test_ndcg_rewards_ranking_the_hit_higher():
    """Precision cannot tell these apart. A carousel shows five items."""
    top = np.array([1, 9, 9, 9, 9])
    bottom = np.array([9, 9, 9, 9, 1])
    assert precision_at_k(top, {1}, k=5) == precision_at_k(bottom, {1}, k=5)
    assert ndcg_at_k(top, {1}, k=5) > ndcg_at_k(bottom, {1}, k=5)


def test_ndcg_is_one_for_a_perfect_ranking():
    assert ndcg_at_k(np.array([1, 2, 3]), {1, 2, 3}, k=3) == pytest.approx(1.0)


def test_ndcg_is_zero_when_nothing_relevant_is_returned():
    assert ndcg_at_k(np.array([7, 8, 9]), {1, 2}, k=3) == 0.0
