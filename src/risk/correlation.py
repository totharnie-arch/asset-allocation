"""
Correlation analysis: rolling and crisis-period correlations.

Usage
-----
    from src.risk.correlation import rolling_correlation, crisis_correlation
    from src.utils.config import load_config

    cfg = load_config()
    roll_corr = rolling_correlation(returns, window=63, cfg=cfg)
    crisis_corr = crisis_correlation(returns, cfg=cfg)
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.utils.config import AppConfig, load_config
from src.utils.validation import validate_returns_frame


def rolling_correlation(
    returns: pd.DataFrame,
    window: int | None = None,
    cfg: AppConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Compute rolling pairwise correlations across all assets.

    Parameters
    ----------
    returns:
        Daily return DataFrame (rows=dates, columns=tickers).
    window:
        Rolling window in trading days.  Defaults to the 'medium' window
        from ``cfg.risk.rolling_windows`` (63 days ≈ 3 months).
    cfg:
        :class:`AppConfig`.

    Returns
    -------
    dict mapping window name to pd.DataFrame of rolling correlations.
    The DataFrame has a DatetimeIndex and MultiIndex columns (asset_i, asset_j).
    """
    if cfg is None:
        cfg = load_config()
    validate_returns_frame(returns)

    if window is None:
        window = cfg.risk.rolling_windows.get("medium", 63)

    result = returns.rolling(window).corr()
    return {f"rolling_{window}d": result}


def crisis_correlation(
    returns: pd.DataFrame,
    cfg: AppConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Compute pairwise correlation matrices for each predefined stress period.

    Returns the full-sample correlation as a baseline plus one matrix per
    crisis window.  Useful for illustrating correlation breakdown / flight-to-safety
    during market dislocations.

    Parameters
    ----------
    returns:
        Daily return DataFrame.
    cfg:
        :class:`AppConfig`; uses ``cfg.stress_loss.stress_periods``.

    Returns
    -------
    dict mapping period_name (or 'full_sample') to pd.DataFrame correlation matrix.
    """
    if cfg is None:
        cfg = load_config()
    validate_returns_frame(returns)

    matrices: dict[str, pd.DataFrame] = {}
    matrices["full_sample"] = returns.corr()

    for period in cfg.stress_loss.stress_periods:
        window = returns.loc[period.start : period.end]
        if window.empty or len(window) < 5:
            continue
        matrices[period.name] = window.corr()

    return matrices


def average_pairwise_correlation(
    returns: pd.DataFrame,
    cfg: AppConfig | None = None,
) -> float:
    """
    Return the average off-diagonal pairwise correlation across all assets.

    A diagnostic for overall portfolio diversification: lower is better.
    """
    if cfg is None:
        cfg = load_config()

    corr = returns.corr()
    n = len(corr)
    if n < 2:
        return np.nan

    mask = ~np.eye(n, dtype=bool)
    off_diag = corr.values[mask]
    return float(off_diag.mean())
