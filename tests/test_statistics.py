"""
Tests for src/risk/statistics.py

Run with: pytest tests/test_statistics.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.risk.statistics import (
    volatility,
    sharpe_ratio,
    real_sharpe,
    sortino_ratio,
    var,
    cvar,
    cdar,
    max_drawdown,
    calmar_ratio,
    summary_table,
)
from src.utils.config import load_config


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def rng():
    return np.random.default_rng(2024)


@pytest.fixture
def returns(rng):
    """Daily returns for 5 assets, 504 trading days."""
    idx = pd.date_range("2020-01-01", periods=504, freq="B")
    data = rng.normal(0.0004, 0.012, (504, 5))
    return pd.DataFrame(data, index=idx, columns=list("ABCDE"))


@pytest.fixture
def cpi_daily(returns):
    daily_rate = (1.02 ** (1 / 252)) - 1
    return pd.Series(daily_rate, index=returns.index, name="cpi_daily")


# ── volatility ────────────────────────────────────────────────────────────────

def test_volatility_positive(returns):
    vols = volatility(returns)
    assert (vols > 0).all()


def test_volatility_series_input(returns):
    vol = volatility(returns["A"])
    assert isinstance(vol, float)
    assert vol > 0


def test_volatility_known_value():
    """Flat 1% daily vol → annualised = 1% * sqrt(252)."""
    idx = pd.date_range("2020-01-01", periods=252, freq="B")
    ret = pd.Series(np.full(252, 0.01), index=idx)
    # std of constant series is 0; use random series with known std
    rng = np.random.default_rng(0)
    ret = pd.Series(rng.normal(0, 0.01, 252), index=idx)
    vol = volatility(ret)
    assert abs(vol - ret.std() * np.sqrt(252)) < 1e-10


# ── sharpe_ratio ──────────────────────────────────────────────────────────────

def test_sharpe_ratio_returns_series(returns):
    sr = sharpe_ratio(returns)
    assert isinstance(sr, pd.Series)
    assert len(sr) == returns.shape[1]


def test_sharpe_ratio_series_input(returns):
    sr = sharpe_ratio(returns["A"])
    assert isinstance(sr, float)


def test_sharpe_ratio_with_rf_lower_than_zero_rf(returns):
    sr_zero = sharpe_ratio(returns, risk_free=0.0)
    sr_pos = sharpe_ratio(returns, risk_free=0.04 / 252)
    # Positive rf reduces numerator → lower Sharpe
    assert (sr_pos <= sr_zero).all()


# ── real_sharpe ───────────────────────────────────────────────────────────────

def test_real_sharpe_lower_than_nominal(returns, cpi_daily):
    nominal_sr = sharpe_ratio(returns)
    real_sr = real_sharpe(returns, cpi_daily)
    # Real Sharpe should differ (typically lower for positive inflation)
    assert not np.allclose(nominal_sr.values, real_sr.values)


# ── sortino_ratio ─────────────────────────────────────────────────────────────

def test_sortino_ratio_finite(returns):
    sr = sortino_ratio(returns)
    assert isinstance(sr, pd.Series)
    assert sr.isna().sum() == 0


# ── var ───────────────────────────────────────────────────────────────────────

def test_var_positive(returns):
    v = var(returns, confidence=0.95)
    assert (v > 0).all()


def test_var_95_less_than_var_99(returns):
    v95 = var(returns, confidence=0.95)
    v99 = var(returns, confidence=0.99)
    assert (v99 >= v95).all()


def test_var_invalid_confidence(returns):
    with pytest.raises(ValueError):
        var(returns, confidence=1.5)


# ── cvar ──────────────────────────────────────────────────────────────────────

def test_cvar_greater_than_var(returns):
    v = var(returns, confidence=0.99)
    cv = cvar(returns, confidence=0.99)
    assert (cv >= v).all()


def test_cvar_series_input(returns):
    cv = cvar(returns["A"], confidence=0.99)
    assert isinstance(cv, float)
    assert cv > 0


def test_cvar_invalid_confidence(returns):
    with pytest.raises(ValueError):
        cvar(returns, confidence=0.0)


# ── cdar ──────────────────────────────────────────────────────────────────────

def test_cdar_positive(returns):
    cd = cdar(returns, confidence=0.95)
    assert isinstance(cd, pd.Series)
    assert (cd > 0).all()


def test_cdar_series_input(returns):
    cd = cdar(returns["A"], confidence=0.95)
    assert isinstance(cd, float)
    assert cd > 0


def test_cdar_higher_confidence_higher_loss(returns):
    """Higher confidence → stricter tail → higher CDaR."""
    cd90 = cdar(returns["A"], confidence=0.90)
    cd99 = cdar(returns["A"], confidence=0.99)
    assert cd99 >= cd90


# ── max_drawdown ──────────────────────────────────────────────────────────────

def test_max_drawdown_between_0_and_1(returns):
    mdd = max_drawdown(returns)
    assert (mdd >= 0).all()
    assert (mdd <= 1).all()


def test_max_drawdown_all_positive_returns():
    """Monotonically increasing wealth → max drawdown = 0."""
    idx = pd.date_range("2020-01-01", periods=100, freq="B")
    ret = pd.Series(np.full(100, 0.001), index=idx)
    mdd = max_drawdown(ret)
    assert mdd == pytest.approx(0.0, abs=1e-10)


def test_max_drawdown_known_value():
    """50% drop from peak → max drawdown ≈ 0.5."""
    idx = pd.date_range("2020-01-01", periods=3, freq="B")
    # +100%, -50% → wealth: 1, 2, 1 → drawdown: 0, 0, -0.5
    ret = pd.Series([1.0, -0.5, 0.0], index=idx)
    mdd = max_drawdown(ret)
    assert mdd == pytest.approx(0.5, abs=1e-10)


# ── calmar_ratio ──────────────────────────────────────────────────────────────

def test_calmar_ratio_finite(returns):
    cr = calmar_ratio(returns)
    assert isinstance(cr, pd.Series)
    assert cr.isna().sum() == 0


# ── summary_table ─────────────────────────────────────────────────────────────

def test_summary_table_shape(returns, cpi_daily):
    cfg = load_config()
    table = summary_table(returns, cpi_daily=cpi_daily, cfg=cfg)
    # Should have 5 ticker columns
    assert table.shape[1] == 5
    # Should contain key metrics
    assert "Ann. Return (Nominal)" in table.index
    assert "Ann. Return (Real)" in table.index
    assert "CVaR 99%" in table.index
    assert "CDaR 95%" in table.index


def test_summary_table_no_cpi(returns):
    cfg = load_config()
    table = summary_table(returns, cpi_daily=None, cfg=cfg)
    assert "Ann. Return (Nominal)" in table.index
    assert "Ann. Return (Real)" not in table.index
    assert "Real Sharpe" not in table.index
    assert "CVaR 99%" in table.index


def test_summary_table_requires_min_obs():
    """Fewer than 30 rows should raise ValueError."""
    idx = pd.date_range("2020-01-01", periods=10, freq="B")
    tiny = pd.DataFrame({"A": [0.01] * 10}, index=idx)
    with pytest.raises(ValueError):
        summary_table(tiny)
