"""Shared pytest fixtures."""

import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest
import pandas as pd
import numpy as np
from datetime import date


@pytest.fixture
def sample_daily_df():
    """Create a minimal valid daily K-line DataFrame for testing."""
    dates = pd.date_range("2024-01-02", "2024-01-31", freq="B")
    n = len(dates)
    np.random.seed(42)
    close = 10.0 + np.cumsum(np.random.randn(n) * 0.2)
    return pd.DataFrame({
        "date": dates,
        "open": close - 0.05,
        "high": close + 0.15,
        "low": close - 0.15,
        "close": close,
        "volume": np.random.randint(10000, 100000, n),
        "amount": close * np.random.randint(10000, 100000, n),
        "symbol": "000001",
    })


@pytest.fixture
def sample_suspended_df(sample_daily_df):
    """DataFrame with some days marked as suspended (volume=0)."""
    df = sample_daily_df.copy()
    df.loc[df.index[5:8], "volume"] = 0
    return df


@pytest.fixture
def sample_dates():
    """Sample trading dates for calendar tests."""
    return [
        date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4),
        date(2024, 1, 5), date(2024, 1, 8),
    ]
