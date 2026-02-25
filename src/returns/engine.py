"""
Return calculation engine.

Supports: simple, log, excess, real (inflation-adjusted), rolling,
resampled, and annualized variants.

All functions accept DataFrames (multiple assets) or Series (single asset)
and return the same type.

Usage
-----
    from src.returns.engine import real_return, annualized_real_return
    from src.data.loader import load_returns, load_inflation_series
    from src.utils.config import load_config

    cfg = load_config()
    ret = load_returns(["SPY", "IEF", "GLD"], cfg)
    cpi = load_inflation_series(cfg)

    real_ret  = real_return(ret, cpi)
    ann_real  = annualized_real_return(real_ret, cfg)
"""

from __future__ import annotations

from typing import Union

import numpy as np
import pandas as pd

from src.utils.config import AppConfig, load_config

_FrameOrSeries = Union[pd.DataFrame, pd.Series]


# ─── Simple / log returns ──────────────────────────────────────────────────────

def simple_returns(prices: _FrameOrSeries) -> _FrameOrSeries:
    """Arithmetic (simple) period returns from price levels. First row dropped."""
    return prices.pct_change().iloc[1:]


def log_returns(prices: _FrameOrSeries) -> _FrameOrSeries:
    """Continuously compounded (log) returns from price levels. First row dropped."""
    return np.log(prices / prices.shift(1)).iloc[1:]


# ─── Excess returns ────────────────────────────────────────────────────────────

def excess_returns(
    returns: _FrameOrSeries,
    risk_free: pd.Series,
) -> _FrameOrSeries:
    """
    Subtract daily risk-free rate from each asset's daily returns.

    Parameters
    ----------
    returns:
        Daily asset returns (DataFrame or Series).
    risk_free:
        Daily risk-free rate Series (e.g. derived from ^IRX annualised yield).
        Must share an index with *returns* (inner join applied).

    Returns
    -------
    DataFrame or Series of excess returns.
    """
    aligned_rf = risk_free.reindex(returns.index).ffill()
    if isinstance(returns, pd.DataFrame):
        return returns.subtract(aligned_rf, axis=0)
    return returns - aligned_rf


# ─── Real (inflation-adjusted) returns ────────────────────────────────────────

def real_return(
    nominal_returns: _FrameOrSeries,
    cpi_daily: pd.Series,
) -> _FrameOrSeries:
    """
    Convert nominal daily returns to real (inflation-adjusted) returns.

    Formula: ``(1 + r_nominal) / (1 + cpi_daily) - 1``

    Parameters
    ----------
    nominal_returns:
        Daily nominal returns (DataFrame or Series).
    cpi_daily:
        Daily CPI-U month-over-month rate (forward-filled from monthly FRED data).
        Use :func:`src.data.loader.load_inflation_series` to obtain this.

    Returns
    -------
    DataFrame or Series of real daily returns aligned to *nominal_returns* index.
    """
    aligned_cpi = cpi_daily.reindex(nominal_returns.index).ffill()
    deflator = 1.0 + aligned_cpi

    if isinstance(nominal_returns, pd.DataFrame):
        real = (1.0 + nominal_returns).divide(deflator, axis=0) - 1.0
    else:
        real = (1.0 + nominal_returns) / deflator - 1.0

    return real


# ─── Annualized returns ───────────────────────────────────────────────────────

def annualized_return(
    returns: _FrameOrSeries,
    cfg: AppConfig | None = None,
) -> _FrameOrSeries:
    """
    Compound annualized (geometric) return.

    Parameters
    ----------
    returns:
        Daily simple returns (DataFrame or Series).
    cfg:
        :class:`AppConfig`; used for ``trading_days_per_year``.

    Returns
    -------
    Scalar or Series of annualized returns.
    """
    if cfg is None:
        cfg = load_config()

    tdy = cfg.risk.trading_days_per_year

    if isinstance(returns, pd.DataFrame):
        n = returns.notna().sum()
        compound = (1.0 + returns).prod()
        return compound ** (tdy / n) - 1.0
    else:
        n = returns.notna().sum()
        compound = (1.0 + returns).prod()
        return float(compound ** (tdy / n) - 1.0)


def annualized_real_return(
    real_returns: _FrameOrSeries,
    cfg: AppConfig | None = None,
) -> _FrameOrSeries:
    """
    Compound annualized real return (alias of :func:`annualized_return`
    intended for real-return series for API clarity).

    Usage example in ``summary_table()`` — reports alongside nominal equivalent.
    """
    return annualized_return(real_returns, cfg=cfg)


# ─── Rolling returns ──────────────────────────────────────────────────────────

def rolling_returns(
    returns: _FrameOrSeries,
    window: int,
    *,
    annualize: bool = False,
    cfg: AppConfig | None = None,
) -> _FrameOrSeries:
    """
    Rolling window compounded return.

    Parameters
    ----------
    returns:
        Daily returns.
    window:
        Rolling window in trading days.
    annualize:
        If True, annualize the rolling window return.
    cfg:
        :class:`AppConfig`; needed if *annualize=True*.
    """
    if cfg is None:
        cfg = load_config()

    rolling_compound = (1.0 + returns).rolling(window).apply(np.prod, raw=True) - 1.0

    if annualize:
        tdy = cfg.risk.trading_days_per_year
        rolling_compound = (1.0 + rolling_compound) ** (tdy / window) - 1.0

    return rolling_compound


# ─── Resampled returns ────────────────────────────────────────────────────────

def resampled_returns(
    prices: _FrameOrSeries,
    frequency: str = "ME",
) -> _FrameOrSeries:
    """
    Compute period returns from prices resampled to a lower frequency.

    Parameters
    ----------
    prices:
        Price levels (not returns).
    frequency:
        Pandas offset alias; e.g. 'ME' (month-end), 'QE' (quarter-end), 'YE' (year-end).
    """
    resampled_prices = prices.resample(frequency).last()
    return resampled_prices.pct_change().iloc[1:]
