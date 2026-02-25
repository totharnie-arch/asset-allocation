"""
Covariance matrix estimators.

Three estimators are provided:
- **sample_cov**      — standard sample covariance (unbiased, but noisy with many assets)
- **ledoit_wolf_cov** — Ledoit-Wolf shrinkage (institutional default; used by BlackRock Aladdin/MSCI Barra)
- **ewm_cov**         — Exponentially-weighted (more responsive to recent regimes)

:func:`estimate_covariance` dispatches to the correct estimator based on
``cfg.covariance.default_estimator``.

Usage
-----
    from src.utils.config import load_config
    from src.risk.covariance import estimate_covariance

    cfg = load_config()
    cov = estimate_covariance(returns, cfg)
    print(f"Condition number: {np.linalg.cond(cov.values):.0f}")
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from src.utils.config import AppConfig, load_config
from src.utils.validation import validate_returns_frame


# ─── Sample covariance ────────────────────────────────────────────────────────

def sample_cov(
    returns: pd.DataFrame,
    cfg: AppConfig | None = None,
    annualize: bool = True,
) -> pd.DataFrame:
    """
    Standard (unbiased) sample covariance matrix.

    Parameters
    ----------
    returns:
        Daily return DataFrame.
    cfg:
        :class:`AppConfig`; used for annualisation factor.
    annualize:
        If True (default), scale by ``trading_days_per_year``.

    Returns
    -------
    pd.DataFrame: symmetric covariance matrix with ticker labels.
    """
    if cfg is None:
        cfg = load_config()
    validate_returns_frame(returns)

    clean = returns.dropna()
    cov = clean.cov()

    if annualize:
        cov = cov * cfg.risk.trading_days_per_year

    return cov


# ─── Ledoit-Wolf shrinkage ────────────────────────────────────────────────────

def ledoit_wolf_cov(
    returns: pd.DataFrame,
    cfg: AppConfig | None = None,
    annualize: bool = True,
) -> pd.DataFrame:
    """
    Ledoit-Wolf shrinkage covariance matrix estimator.

    The institutional standard for portfolios with many assets (typically
    n_assets > 20).  Shrinks the noisy sample covariance towards a structured
    target, dramatically improving numerical conditioning and out-of-sample
    performance of optimised portfolios.

    Parameters
    ----------
    returns:
        Daily return DataFrame.
    cfg:
        :class:`AppConfig`.
    annualize:
        If True (default), scale by ``trading_days_per_year``.

    Returns
    -------
    pd.DataFrame: Ledoit-Wolf shrunk covariance matrix.
    """
    if cfg is None:
        cfg = load_config()
    validate_returns_frame(returns)

    clean = returns.dropna()
    lw = LedoitWolf()
    lw.fit(clean.values)

    cov_matrix = lw.covariance_
    if annualize:
        cov_matrix = cov_matrix * cfg.risk.trading_days_per_year

    return pd.DataFrame(cov_matrix, index=clean.columns, columns=clean.columns)


# ─── EWM covariance ───────────────────────────────────────────────────────────

def ewm_cov(
    returns: pd.DataFrame,
    cfg: AppConfig | None = None,
    halflife: int | None = None,
    annualize: bool = True,
) -> pd.DataFrame:
    """
    Exponentially-weighted (EWM) covariance matrix — more responsive to
    recent market regimes than the sample estimator.

    Parameters
    ----------
    returns:
        Daily return DataFrame.
    cfg:
        :class:`AppConfig`.
    halflife:
        Half-life in trading days.  Defaults to ``cfg.covariance.ewm_halflife``.
    annualize:
        If True (default), scale by ``trading_days_per_year``.

    Returns
    -------
    pd.DataFrame: EWM covariance matrix at the final observation.
    """
    if cfg is None:
        cfg = load_config()
    validate_returns_frame(returns)

    if halflife is None:
        halflife = cfg.covariance.ewm_halflife

    clean = returns.dropna()

    # pandas ewm().cov() returns a MultiIndex DataFrame; take the last date slice
    ewm_result = clean.ewm(halflife=halflife, min_periods=halflife // 2).cov()
    last_date = ewm_result.index.get_level_values(0)[-1]
    cov_matrix = ewm_result.loc[last_date]

    if annualize:
        cov_matrix = cov_matrix * cfg.risk.trading_days_per_year

    cov_matrix.index = clean.columns
    cov_matrix.columns = clean.columns
    return cov_matrix


# ─── Dispatcher ───────────────────────────────────────────────────────────────

def estimate_covariance(
    returns: pd.DataFrame,
    cfg: AppConfig | None = None,
    *,
    estimator: str | None = None,
    annualize: bool = True,
) -> pd.DataFrame:
    """
    Estimate a covariance matrix using the configured (or specified) estimator.

    Parameters
    ----------
    returns:
        Daily return DataFrame.
    cfg:
        :class:`AppConfig`; uses ``cfg.covariance.default_estimator`` if
        *estimator* is None.
    estimator:
        Override: 'sample', 'ledoit_wolf', or 'ewm'.
    annualize:
        If True (default), annualise the result.

    Returns
    -------
    pd.DataFrame: covariance matrix.

    Raises
    ------
    ValueError: if *estimator* is not one of the supported options.
    """
    if cfg is None:
        cfg = load_config()

    name = estimator or cfg.covariance.default_estimator

    _dispatch = {
        "sample": sample_cov,
        "ledoit_wolf": ledoit_wolf_cov,
        "ewm": ewm_cov,
    }

    if name not in _dispatch:
        raise ValueError(
            f"Unknown covariance estimator '{name}'. "
            f"Choose from: {list(_dispatch.keys())}"
        )

    return _dispatch[name](returns, cfg, annualize=annualize)


# ─── Diagnostics ──────────────────────────────────────────────────────────────

def condition_number(cov: pd.DataFrame) -> float:
    """Return the condition number of *cov* (eigenvalue ratio max/min)."""
    return float(np.linalg.cond(cov.values))


def is_positive_definite(cov: pd.DataFrame, tol: float = 1e-8) -> bool:
    """Return True if *cov* is positive definite (all eigenvalues > tol)."""
    eigenvalues = np.linalg.eigvalsh(cov.values)
    return bool(eigenvalues.min() > tol)
