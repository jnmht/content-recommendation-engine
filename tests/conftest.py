import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from recommendation_engine.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def config():
    return load_config("config/default.yaml")


@pytest.fixture
def toy_interactions():
    """Twelve users, six items, with a clear two-cluster structure.

    Users 0-5 like items 0-2; users 6-11 like items 3-5. Item similarity should
    recover the clusters and nothing else.
    """
    rows = []
    timestamp = 1_000_000
    rng = np.random.default_rng(0)
    for user in range(12):
        preferred, other = ([0, 1, 2], [3, 4, 5]) if user < 6 else ([3, 4, 5], [0, 1, 2])
        # Rating variance is required: mean-centring zeroes a user who gives
        # every item the same score, and such a user contributes nothing to
        # similarity. Every user therefore rates their cluster highly and one
        # item from the other cluster poorly.
        for item in preferred:
            rows.append({"user_id": user, "item_id": item,
                         "rating": int(rng.integers(4, 6)), "timestamp": timestamp})
            timestamp += 100
        rows.append({"user_id": user, "item_id": other[user % 3],
                     "rating": int(rng.integers(1, 3)), "timestamp": timestamp})
        timestamp += 100
    return pd.DataFrame(rows)
