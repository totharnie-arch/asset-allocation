"""
Geltner (1993) smoothing / desmoothing and composite return blending.

The Geltner forward-smoothing formula mimics the smoothed NAV reporting
that pension funds receive from private GPs (PE, real estate, infrastructure):

    r_smoothed(t) = (1 − α) × r_proxy(t) + α × r_smoothed(t−1)

α ∈ [0, 1).  Higher α → more smoothing (lower apparent volatility, lagged
behaviour).  α = 0 leaves the series unchanged (mark-to-market assets).

Desmoothing recovers true underlying returns from a smoothed series:

    r_true(t) = [r_smoothed(t) − α × r_smoothed(t−1)] / (1 − α)

Reference
---------
Geltner, D. (1993). Estimating market values from appraised values without
assuming an efficient market. Journal of Real Estate Research, 8(3), 325–345.
"""

from __future__ import annotations

import pandas as pd


def blend_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """
    Weighted blend of multiple return series into a single composite.

    Only tickers present in *returns* are used; any ticker in *weights* that
    is absent from *returns* columns is silently dropped and the remaining
    weights are renormalized to sum to 1.0.

    A composite row is NaN if ANY constituent return is NaN for that date;
    those rows are removed before returning.

    Parameters
    ----------
    returns:
        DataFrame of daily returns (columns = tickers).
    weights:
        Dict mapping ticker → weight.  Need not sum to 1.0; normalized internally.

    Returns
    -------
    pd.Series named 'composite' with NaN rows dropped.
    """
    w = pd.Series({k: float(v) for k, v in weights.items()})
    available = [t for t in w.index if t in returns.columns]

    if not available:
        raise ValueError(
            f"None of the requested tickers {list(w.index)} found in returns "
            f"(available columns: {list(returns.columns[:15])})."
        )

    # Renormalize to available tickers only
    w_avail = w.loc[available]
    w_avail = w_avail / w_avail.sum()

    sub = returns[available]

    # skipna=False: if any constituent is NaN for a row, the composite is NaN
    composite = sub.mul(w_avail, axis=1).sum(axis=1, skipna=False)
    composite.name = "composite"
    return composite.dropna()


def apply_smoothing(returns: pd.Series, alpha: float) -> pd.Series:
    """
    Geltner (1993) forward-smoothing.

    r_smoothed(t) = (1 − α) × r_proxy(t) + α × r_smoothed(t−1)

    Parameters
    ----------
    returns:
        Daily raw return Series (should be NaN-free; call .dropna() first).
    alpha:
        Smoothing parameter ∈ [0, 1).  ``alpha=0`` returns the input unchanged.

    Returns
    -------
    pd.Series of smoothed returns with the same index as *returns*.
    """
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"alpha must be in [0, 1); got {alpha!r}")

    if alpha == 0.0:
        return returns.copy()

    values = returns.to_numpy(dtype=float, copy=True)
    for i in range(1, len(values)):
        values[i] = (1.0 - alpha) * values[i] + alpha * values[i - 1]

    return pd.Series(values, index=returns.index, name=returns.name)


def desmooth(smoothed: pd.Series, alpha: float) -> pd.Series:
    """
    Geltner (1993) inverse — recover true returns from a smoothed series.

    r_true(t) = [r_smoothed(t) − α × r_smoothed(t−1)] / (1 − α)

    Parameters
    ----------
    smoothed:
        Smoothed return Series.
    alpha:
        Smoothing parameter originally used ∈ [0, 1).
        ``alpha=0`` returns the input unchanged.

    Returns
    -------
    pd.Series of desmoothed returns with the same index as *smoothed*.
    """
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"alpha must be in [0, 1); got {alpha!r}")

    if alpha == 0.0:
        return smoothed.copy()

    values = smoothed.to_numpy(dtype=float, copy=True)
    result = values.copy()
    for i in range(1, len(values)):
        result[i] = (values[i] - alpha * values[i - 1]) / (1.0 - alpha)

    return pd.Series(result, index=smoothed.index, name=smoothed.name)
