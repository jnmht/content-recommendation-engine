"""Interaction loading, filtering, and temporal splitting."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config

LOGGER = logging.getLogger(__name__)


class InteractionError(ValueError):
    """Raised when the interaction log violates its contract."""


def load_interactions(config: Config) -> pd.DataFrame:
    """Read the interaction log and apply density filters.

    Users and items below the interaction floor are removed **iteratively**:
    dropping sparse items can push a user below the floor, and vice versa. A
    single pass leaves the matrix in a state the filters were meant to prevent.
    """
    data = config.data
    path = config.resolve(data.interactions_path)
    if not path.exists():
        raise FileNotFoundError(f"Interactions not found at {path}. See data/README.md.")

    frame = pd.read_csv(
        path,
        sep="\t",
        names=[data.user_column, data.item_column, data.rating_column, data.timestamp_column],
    )
    frame = frame.drop_duplicates(subset=[data.user_column, data.item_column], keep="last")

    before = len(frame)
    for iteration in range(10):
        item_counts = frame[data.item_column].value_counts()
        user_counts = frame[data.user_column].value_counts()
        keep_items = item_counts[item_counts >= data.min_item_interactions].index
        keep_users = user_counts[user_counts >= data.min_user_interactions].index

        filtered = frame[
            frame[data.item_column].isin(keep_items) & frame[data.user_column].isin(keep_users)
        ]
        if len(filtered) == len(frame):
            LOGGER.info("Density filter converged after %d iterations.", iteration)
            break
        frame = filtered
    else:
        LOGGER.warning("Density filter did not converge in 10 iterations.")

    frame = frame.reset_index(drop=True)
    LOGGER.info(
        "Interactions: %d (%d removed), %d users, %d items, density %.3f%%",
        len(frame),
        before - len(frame),
        frame[data.user_column].nunique(),
        frame[data.item_column].nunique(),
        100 * len(frame) / (frame[data.user_column].nunique() * frame[data.item_column].nunique()),
    )
    return frame


def load_catalogue(config: Config) -> pd.DataFrame:
    path = config.resolve(config.data.catalogue_path)
    if not path.exists():
        raise FileNotFoundError(f"Catalogue not found at {path}.")
    return pd.read_csv(path)


def temporal_split(frame: pd.DataFrame, config: Config):
    """Split on time: train on the past, evaluate on the future.

    A recommender is always used to predict the future from the past. A random
    split hands the model interactions that happened *after* the ones it is
    scored on — the purest form of target leakage available in this problem, and
    one that inflates every metric substantially.

    The split point is a global timestamp quantile rather than a per-user one,
    because the production system is retrained on a schedule and serves all
    users from one snapshot.
    """
    data, split = config.data, config.split
    if split.mode != "temporal":
        raise ValueError(f"Unsupported split mode '{split.mode}'.")

    ordered = frame.sort_values(data.timestamp_column).reset_index(drop=True)
    test_cut = ordered[data.timestamp_column].quantile(1 - split.test_fraction)
    validation_cut = ordered[data.timestamp_column].quantile(
        1 - split.test_fraction - split.validation_fraction
    )

    train = ordered[ordered[data.timestamp_column] <= validation_cut]
    validation = ordered[
        (ordered[data.timestamp_column] > validation_cut)
        & (ordered[data.timestamp_column] <= test_cut)
    ]
    test = ordered[ordered[data.timestamp_column] > test_cut]

    LOGGER.info(
        "Temporal split — train %d (to %s) | validation %d | test %d (SEALED, from %s)",
        len(train),
        pd.to_datetime(validation_cut, unit="s").date(),
        len(validation),
        len(test),
        pd.to_datetime(test_cut, unit="s").date(),
    )

    # Cold-start reporting. Items and users appearing only after the split point
    # cannot be recommended by a model fitted before it, and the share of the
    # evaluation set they represent is a hard ceiling on achievable recall.
    unseen_items = set(test[data.item_column]) - set(train[data.item_column])
    unseen_users = set(test[data.user_column]) - set(train[data.user_column])
    if unseen_items or unseen_users:
        LOGGER.info(
            "Cold start in the sealed split: %d items and %d users unseen in training. "
            "They bound achievable recall and are reported, not filtered away.",
            len(unseen_items),
            len(unseen_users),
        )

    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)


def build_matrix(frame: pd.DataFrame, config: Config):
    """Dense user-item rating matrix, plus the index maps."""
    data = config.data
    users = np.sort(frame[data.user_column].unique())
    items = np.sort(frame[data.item_column].unique())
    user_index = {user: i for i, user in enumerate(users)}
    item_index = {item: i for i, item in enumerate(items)}

    matrix = np.zeros((len(users), len(items)), dtype=np.float32)
    rows = frame[data.user_column].map(user_index).to_numpy()
    columns = frame[data.item_column].map(item_index).to_numpy()
    matrix[rows, columns] = frame[data.rating_column].to_numpy()

    return matrix, user_index, item_index


def positives(frame: pd.DataFrame, config: Config) -> dict[int, set[int]]:
    """Per-user set of items rated at or above the positive threshold.

    Only these count as recommendation targets. An item a user rated two stars
    was seen and disliked — information about the user, but not something the
    engine should have surfaced.
    """
    data = config.data
    liked = frame[frame[data.rating_column] >= data.positive_threshold]
    return liked.groupby(data.user_column)[data.item_column].apply(set).to_dict()
