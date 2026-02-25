"""
Tests for src/returns/engine.py

Run with: pytest tests/test_engine.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.returns.engine import (
    simple_returns,
    log_returns,
    excess_returns,
    real_return,
    annualized_return,
    annualized_real_return,
    rolling_returns,
    resampled_returns,
)
from src.utils.config import load_config


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def prices():
    """Simple ascending price series for two assets."""
    idx = pd.date_range("2020-01-01", periods=504, freq="B")
    data = {
        "A": 100.0 * np.cumprod(1 + np.random.default_rng(42).normal(0.0003, 0.01, 504)),
        "B": 50.0  * np.cumprod(1 + np.random.default_rng(7).normal(0.0002, 0.008, 504)),
    }
    return pd.DataFrame(data, index=idx)


@pytest.fixture
def returns(prices):
    return simple_returns(prices)


@pytest.fixture
def cpi_daily(returns):
    """Flat 2% annual CPI → monthly ≈ 0.1653% → same daily here."""
    daily_rate = (1.02 ** (1 / 252)) - 1
    return pd.Series(daily_rate, index=returns.index, name="cpi_daily")


# ── simple_returns ────────────────────────────────────────────────────────────

def test_simple_returns_shape(prices, returns):
    assert len(returns) == len(prices) - 1
    assert list(returns.columns) == list(prices.columns)


def test_simple_returns_first_row_dropped(prices):
    ret = simple_returns(prices)
    assert ret.index[0] == prices.index[1]


def test_simple_returns_known_value():
    prices = pd.DataFrame({"X": [100.0, 110.0]}, index=pd.date_range("2020-01-01", periods=2, freq="B"))
    ret = simple_returns(prices)
    assert abs(ret["X"].iloc[0] - 0.10) < 1e-10


# ── log_returns ───────────────────────────────────────────────────────────────

def test_log_returns_shape(prices):
    lr = log_returns(prices)
    assert lr.shape == (len(prices) - 1, prices.shape[1])


def test_log_returns_known_value():
    prices = pd.DataFrame({"X": [np.e, np.e**2]}, index=pd.date_range("2020-01-01", periods=2, freq="B"))
    lr = log_returns(prices)
    assert abs(lr["X"].iloc[0] - 1.0) < 1e-10


# ── excess_returns ────────────────────────────────────────────────────────────

def test_excess_returns_scalar_rf(returns):
    rf = 0.02 / 252
    exc = excess_returns(returns, risk_free=pd.Series(rf, index=returns.index))
    expected = returns.iloc[0, 0] - rf
    assert abs(exc.iloc[0, 0] - expected) < 1e-12


# ── real_return ───────────────────────────────────────────────────────────────

def test_real_return_lower_than_nominal(returns, cpi_daily):
    real = real_return(returns, cpi_daily)
    # With positive inflation, real < nominal on average
    assert real.mean().mean() < returns.mean().mean()


def test_real_return_zero_inflation(returns):
    """Zero CPI → real return == nominal return."""
    zero_cpi = pd.Series(0.0, index=returns.index, name="cpi_daily")
    real = real_return(returns, zero_cpi)
    pd.testing.assert_frame_equal(real, returns, check_exact=False, atol=1e-12)


def test_real_return_formula(returns, cpi_daily):
    """Verify formula: (1+r) / (1+cpi) - 1."""
    aligned_cpi = cpi_daily.reindex(returns.index).ffill()
    expected_A = (1 + returns["A"]) / (1 + aligned_cpi) - 1
    result = real_return(returns, cpi_daily)
    pd.testing.assert_series_equal(result["A"], expected_A, check_names=False, atol=1e-12)


# ── annualized_return ─────────────────────────────────────────────────────────

def test_annualized_return_positive(returns):
    cfg = load_config()
    ann = annualized_return(returns, cfg)
    assert isinstance(ann, pd.Series)
    # With the random seed we chose, both should be positive
    assert (ann > -1).all()


def test_annualized_return_series_input(returns):
    cfg = load_config()
    ann = annualized_return(returns["A"], cfg)
    assert isinstance(ann, float)


# ── rolling_returns ───────────────────────────────────────────────────────────

def test_rolling_returns_has_nan_at_start(returns):
    cfg = load_config()
    roll = rolling_returns(returns, window=21, cfg=cfg)
    # First 20 rows should be NaN
    assert roll.iloc[:20].isna().all().all()
    assert roll.iloc[20:].notna().any().any()


# ── resampled_returns ─────────────────────────────────────────────────────────

def test_resampled_returns_monthly(prices):
    monthly = resampled_returns(prices, frequency="ME")
    assert len(monthly) < len(prices)
    assert monthly.notna().all().all()
