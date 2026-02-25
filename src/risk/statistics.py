"""
Risk statistics for institutional portfolio analysis.

Functions
---------
- volatility           — annualised standard deviation
- sharpe_ratio         — annualised Sharpe ratio (nominal)
- real_sharpe          — annualised Sharpe on real (CPI-adjusted) returns
- sortino_ratio        — downside deviation-based ratio
- var                  — Value at Risk (historical)
- cvar                 — CVaR / Expected Shortfall (primary stress metric, default 99th pct)
- cdar                 — Conditional Drawdown at Risk (secondary diagnostic, default 95th pct)
- stress_period_loss   — worst portfolio return in predefined crisis windows (Phase 3 SPML)
- max_drawdown         — maximum peak-to-trough drawdown
- calmar_ratio         — annualised return / |max drawdown|
- summary_table        — presentation-ready DataFrame of all metrics

All functions accept ``pd.DataFrame`` (multiple assets) or ``pd.Series``
(single asset) and return consistent types.
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np
import pandas as pd

from src.utils.config import AppConfig, StressPeriod, load_config
from src.utils.validation import (
    require_confidence_level,
    require_min_observations,
    validate_returns_frame,
)

_FrameOrSeries = Union[pd.DataFrame, pd.Series]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _annfactor(cfg: AppConfig) -> int:
    return cfg.risk.trading_days_per_year


def _as_frame(x: _FrameOrSeries) -> pd.DataFrame:
    if isinstance(x, pd.Series):
        return x.to_frame()
    return x


# ─── Volatility ───────────────────────────────────────────────────────────────

def volatility(
    returns: _FrameOrSeries,
    cfg: AppConfig | None = None,
) -> _FrameOrSeries:
    """
    Annualised standard deviation.

    Parameters
    ----------
    returns:
        Daily return DataFrame or Series.
    cfg:
        :class:`AppConfig`; used for ``trading_days_per_year``.

    Returns
    -------
    Scalar or Series of annualised volatility.
    """
    if cfg is None:
        cfg = load_config()
    ann = _annfactor(cfg)

    if isinstance(returns, pd.DataFrame):
        return returns.std() * np.sqrt(ann)
    return float(returns.std() * np.sqrt(ann))


# ─── Sharpe (nominal) ─────────────────────────────────────────────────────────

def sharpe_ratio(
    returns: _FrameOrSeries,
    risk_free: float | pd.Series = 0.0,
    cfg: AppConfig | None = None,
) -> _FrameOrSeries:
    """
    Annualised Sharpe ratio using nominal returns.

    Parameters
    ----------
    returns:
        Daily nominal return DataFrame or Series.
    risk_free:
        Daily risk-free rate (scalar or Series).  Use 0 for a simplified ratio.
    cfg:
        :class:`AppConfig`.

    Returns
    -------
    Scalar or Series of Sharpe ratios.
    """
    if cfg is None:
        cfg = load_config()
    ann = _annfactor(cfg)

    if isinstance(risk_free, (int, float)):
        rf_daily = risk_free / ann
        excess = returns - rf_daily
    else:
        rf_daily = risk_free.reindex(returns.index).ffill()
        if isinstance(returns, pd.DataFrame):
            excess = returns.subtract(rf_daily, axis=0)
        else:
            excess = returns - rf_daily

    if isinstance(returns, pd.DataFrame):
        return (excess.mean() / excess.std()) * np.sqrt(ann)
    return float((excess.mean() / excess.std()) * np.sqrt(ann))


# ─── Real Sharpe ──────────────────────────────────────────────────────────────

def real_sharpe(
    nominal_returns: _FrameOrSeries,
    cpi_daily: pd.Series,
    risk_free: float | pd.Series = 0.0,
    cfg: AppConfig | None = None,
) -> _FrameOrSeries:
    """
    Annualised Sharpe ratio computed on **real** (inflation-adjusted) returns.

    Formula: ``(mean_real_excess / std_real) * sqrt(trading_days_per_year)``
    where ``real_excess = real_return - rf_daily``.

    Parameters
    ----------
    nominal_returns:
        Daily nominal return DataFrame or Series.
    cpi_daily:
        Daily CPI-U forward-filled from monthly FRED data.
        Use :func:`src.data.loader.load_inflation_series`.
    risk_free:
        Daily risk-free rate (scalar or Series).
    cfg:
        :class:`AppConfig`.
    """
    from src.returns.engine import real_return as _real_return

    if cfg is None:
        cfg = load_config()

    real = _real_return(nominal_returns, cpi_daily)
    return sharpe_ratio(real, risk_free=risk_free, cfg=cfg)


# ─── Sortino ──────────────────────────────────────────────────────────────────

def sortino_ratio(
    returns: _FrameOrSeries,
    mar: float | None = None,
    cfg: AppConfig | None = None,
) -> _FrameOrSeries:
    """
    Annualised Sortino ratio: mean excess return / downside deviation.

    Parameters
    ----------
    returns:
        Daily return DataFrame or Series.
    mar:
        Minimum Acceptable Return (daily).  Defaults to ``cfg.risk.mar``.
    cfg:
        :class:`AppConfig`.
    """
    if cfg is None:
        cfg = load_config()
    ann = _annfactor(cfg)
    if mar is None:
        mar = cfg.risk.mar

    downside = returns.copy()
    if isinstance(returns, pd.DataFrame):
        downside = downside.clip(upper=mar)
    else:
        downside = downside.clip(upper=mar)

    downside_sq = (downside - mar) ** 2

    if isinstance(returns, pd.DataFrame):
        dd_vol = np.sqrt(downside_sq.mean()) * np.sqrt(ann)
        mean_exc = (returns.mean() - mar) * ann
        return mean_exc / dd_vol
    else:
        dd_vol = float(np.sqrt(float(downside_sq.mean())) * np.sqrt(ann))
        mean_exc = float((returns.mean() - mar) * ann)
        return mean_exc / dd_vol if dd_vol != 0 else np.nan


# ─── Value at Risk ────────────────────────────────────────────────────────────

def var(
    returns: _FrameOrSeries,
    confidence: float = 0.95,
) -> _FrameOrSeries:
    """
    Historical Value at Risk (non-parametric).

    Returns the *loss* at the given *confidence* level (positive value = loss).

    Parameters
    ----------
    returns:
        Daily return DataFrame or Series.
    confidence:
        Confidence level, e.g. 0.95 for 95th percentile.
    """
    require_confidence_level(confidence)
    q = 1.0 - confidence

    if isinstance(returns, pd.DataFrame):
        return -returns.quantile(q)
    return float(-returns.quantile(q))


# ─── CVaR / Expected Shortfall ────────────────────────────────────────────────

def cvar(
    returns: _FrameOrSeries,
    confidence: float = 0.99,
) -> _FrameOrSeries:
    """
    CVaR (Expected Shortfall / Conditional VaR) at *confidence* level.

    The institutional standard stress-loss metric (Basel III / FRTB).
    Returns the **expected** loss in the worst ``(1 - confidence)`` fraction
    of days — positive value means expected loss magnitude.

    Parameters
    ----------
    returns:
        Daily return DataFrame or Series.
    confidence:
        Confidence level.  Default 0.99 = worst 1% of days.

    Returns
    -------
    Scalar or Series: expected loss in worst tail (positive = loss).
    """
    require_confidence_level(confidence, "cvar_confidence")
    q = 1.0 - confidence

    if isinstance(returns, pd.DataFrame):
        result = {}
        for col in returns.columns:
            col_ret = returns[col].dropna()
            threshold = col_ret.quantile(q)
            tail = col_ret[col_ret <= threshold]
            result[col] = -tail.mean() if len(tail) > 0 else np.nan
        return pd.Series(result, name=f"CVaR_{int(confidence*100)}")
    else:
        s = returns.dropna()
        threshold = s.quantile(q)
        tail = s[s <= threshold]
        return float(-tail.mean()) if len(tail) > 0 else np.nan


# ─── CDaR — Conditional Drawdown at Risk ─────────────────────────────────────

def _compute_drawdown_series(returns: pd.Series) -> pd.Series:
    """
    Compute the drawdown series (depth of underwater period) for a return series.

    Returns a Series of non-positive values representing the current drawdown
    at each date as a fraction of the prior peak.
    """
    wealth = (1.0 + returns.fillna(0)).cumprod()
    peak = wealth.cummax()
    drawdown = wealth / peak - 1.0
    return drawdown


def cdar(
    returns: _FrameOrSeries,
    confidence: float = 0.95,
) -> _FrameOrSeries:
    """
    Conditional Drawdown at Risk (CDaR) at *confidence* level.

    CDaR measures the **expected drawdown** in the worst ``(1 - confidence)``
    fraction of drawdown episodes.  Unlike CVaR (which only looks at single-day
    losses), CDaR penalises multi-month underwater periods, making it a superior
    diagnostic for long-horizon institutional mandates.

    Reference: Chekhlov, Uryasev & Zabarankin (2005), "Drawdown Measure in
    Portfolio Optimization."

    Parameters
    ----------
    returns:
        Daily return DataFrame or Series.
    confidence:
        Confidence level.  Default 0.95 = expected drawdown in worst 5% episodes.

    Returns
    -------
    Scalar or Series: expected drawdown magnitude in worst tail (positive = loss).
    """
    require_confidence_level(confidence, "cdar_confidence")
    q = 1.0 - confidence

    if isinstance(returns, pd.DataFrame):
        result = {}
        for col in returns.columns:
            dd = _compute_drawdown_series(returns[col].dropna())
            threshold = dd.quantile(q)
            tail = dd[dd <= threshold]
            result[col] = -tail.mean() if len(tail) > 0 else np.nan
        return pd.Series(result, name=f"CDaR_{int(confidence*100)}")
    else:
        dd = _compute_drawdown_series(returns.dropna())
        threshold = dd.quantile(q)
        tail = dd[dd <= threshold]
        return float(-tail.mean()) if len(tail) > 0 else np.nan


# ─── Stress Period Max Loss ───────────────────────────────────────────────────

def stress_period_loss(
    returns: _FrameOrSeries,
    stress_periods: Sequence[StressPeriod],
) -> pd.DataFrame:
    """
    Stress-Period Maximum Loss (SPML) across predefined crisis windows.

    Computes the **worst single-day loss** and the **cumulative return** for each
    asset during each named stress period.  Used in Phase 3 scenario analysis and
    Phase 4 board reporting.

    Parameters
    ----------
    returns:
        Daily return DataFrame (rows=dates, columns=tickers).
    stress_periods:
        Sequence of :class:`StressPeriod` dataclasses from config.

    Returns
    -------
    pd.DataFrame
        MultiIndex DataFrame with levels (period_name, metric) on rows and
        ticker columns.  Metrics: 'worst_day', 'cumulative_return'.
    """
    df = _as_frame(returns)
    records = []

    for period in stress_periods:
        window = df.loc[period.start : period.end]
        if window.empty:
            continue

        worst_day = window.min()
        cumulative = (1.0 + window).prod() - 1.0

        records.append(
            pd.concat(
                [worst_day.rename("worst_day"), cumulative.rename("cumulative_return")],
                axis=1,
            ).assign(period=period.name)
        )

    if not records:
        return pd.DataFrame()

    result = pd.concat(records).reset_index()
    result = result.rename(columns={"index": "ticker"})
    result = result.set_index(["period", "ticker"])
    return result


# ─── Max Drawdown ─────────────────────────────────────────────────────────────

def max_drawdown(returns: _FrameOrSeries) -> _FrameOrSeries:
    """
    Maximum peak-to-trough drawdown (as a positive fraction, e.g. 0.50 = 50% loss).

    Parameters
    ----------
    returns:
        Daily return DataFrame or Series.
    """
    if isinstance(returns, pd.DataFrame):
        return returns.apply(lambda col: float(-_compute_drawdown_series(col.dropna()).min()))
    else:
        return float(-_compute_drawdown_series(returns.dropna()).min())


# ─── Calmar Ratio ─────────────────────────────────────────────────────────────

def calmar_ratio(
    returns: _FrameOrSeries,
    cfg: AppConfig | None = None,
) -> _FrameOrSeries:
    """
    Calmar ratio: annualised return / maximum drawdown.

    Parameters
    ----------
    returns:
        Daily return DataFrame or Series.
    cfg:
        :class:`AppConfig`.
    """
    from src.returns.engine import annualized_return

    if cfg is None:
        cfg = load_config()

    ann_ret = annualized_return(returns, cfg)
    mdd = max_drawdown(returns)

    if isinstance(returns, pd.DataFrame):
        return ann_ret / mdd.replace(0, np.nan)
    return ann_ret / mdd if mdd != 0 else np.nan


# ─── Summary Table ────────────────────────────────────────────────────────────

def summary_table(
    returns: pd.DataFrame,
    cpi_daily: pd.Series | None = None,
    risk_free: float | pd.Series = 0.0,
    cfg: AppConfig | None = None,
) -> pd.DataFrame:
    """
    Presentation-ready risk/return summary table for all assets.

    Columns (in order)
    ------------------
    - Ann. Return (Nominal)   — geometric annualised nominal return
    - Ann. Return (Real)      — geometric annualised real return (if *cpi_daily* provided)
    - Ann. Volatility         — annualised standard deviation
    - Sharpe Ratio            — nominal Sharpe
    - Real Sharpe             — real Sharpe (if *cpi_daily* provided)
    - Sortino Ratio           — downside deviation ratio
    - Max Drawdown            — peak-to-trough maximum loss
    - Calmar Ratio            — ann. return / max drawdown
    - VaR 95%                 — historical 1-day VaR at 95th pct
    - CVaR 99%                — expected loss in worst 1% of days (primary stress metric)
    - CDaR 95%                — expected drawdown in worst 5% episodes (secondary diagnostic)

    Parameters
    ----------
    returns:
        Daily nominal return DataFrame (rows=dates, columns=tickers).
    cpi_daily:
        Daily CPI-U inflation rate from :func:`src.data.loader.load_inflation_series`.
        If None, real-return columns are omitted.
    risk_free:
        Daily risk-free rate (scalar or Series; 0 = simplified ratio).
    cfg:
        :class:`AppConfig`.

    Returns
    -------
    pd.DataFrame
        Metrics as rows, tickers as columns (transposed for readability).
    """
    from src.returns.engine import annualized_return, real_return, annualized_real_return

    if cfg is None:
        cfg = load_config()

    validate_returns_frame(returns, name="returns", min_obs=30)

    metrics: dict[str, pd.Series] = {}

    # Nominal annualised return
    metrics["Ann. Return (Nominal)"] = annualized_return(returns, cfg)

    # Real annualised return
    if cpi_daily is not None:
        real_ret = real_return(returns, cpi_daily)
        metrics["Ann. Return (Real)"] = annualized_real_return(real_ret, cfg)

    # Volatility
    metrics["Ann. Volatility"] = volatility(returns, cfg)

    # Sharpe (nominal)
    metrics["Sharpe Ratio"] = sharpe_ratio(returns, risk_free=risk_free, cfg=cfg)

    # Sharpe (real)
    if cpi_daily is not None:
        metrics["Real Sharpe"] = real_sharpe(returns, cpi_daily, risk_free=risk_free, cfg=cfg)

    # Sortino
    metrics["Sortino Ratio"] = sortino_ratio(returns, cfg=cfg)

    # Max drawdown
    metrics["Max Drawdown"] = max_drawdown(returns)

    # Calmar
    metrics["Calmar Ratio"] = calmar_ratio(returns, cfg)

    # VaR 95%
    metrics["VaR 95%"] = var(returns, confidence=0.95)

    # CVaR 99% — primary stress-loss metric
    cvar_conf = cfg.stress_loss.cvar_confidence
    metrics[f"CVaR {int(cvar_conf*100)}%"] = cvar(returns, confidence=cvar_conf)

    # CDaR 95% — secondary diagnostic
    cdar_conf = cfg.stress_loss.cdar_confidence
    metrics[f"CDaR {int(cdar_conf*100)}%"] = cdar(returns, confidence=cdar_conf)

    table = pd.DataFrame(metrics).T
    table.index.name = "Metric"
    return table
