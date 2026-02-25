"""
Input / output schema guards.

All public functions raise ``ValueError`` with a descriptive message on failure.
They return their validated input on success so callers can chain them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def require_dataframe(obj: object, name: str = "input") -> pd.DataFrame:
    """Raise if *obj* is not a non-empty DataFrame."""
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame for '{name}', got {type(obj).__name__}")
    if obj.empty:
        raise ValueError(f"'{name}' DataFrame is empty.")
    return obj


def require_series(obj: object, name: str = "input") -> pd.Series:
    """Raise if *obj* is not a non-empty Series."""
    if not isinstance(obj, pd.Series):
        raise TypeError(f"Expected pd.Series for '{name}', got {type(obj).__name__}")
    if obj.empty:
        raise ValueError(f"'{name}' Series is empty.")
    return obj


def require_datetime_index(df: pd.DataFrame | pd.Series, name: str = "input") -> None:
    """Raise if the index is not a DatetimeIndex."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(
            f"'{name}' must have a DatetimeIndex, got {type(df.index).__name__}"
        )


def require_no_all_nan_columns(df: pd.DataFrame, name: str = "returns") -> pd.DataFrame:
    """Drop columns that are entirely NaN and warn, or raise if all columns are NaN."""
    all_nan_cols = df.columns[df.isna().all()].tolist()
    if all_nan_cols:
        import warnings
        warnings.warn(
            f"'{name}': dropping all-NaN columns: {all_nan_cols}", stacklevel=2
        )
        df = df.drop(columns=all_nan_cols)
    if df.empty:
        raise ValueError(f"'{name}' has no valid (non-NaN) columns after cleaning.")
    return df


def require_weights_sum_to_one(
    weights: np.ndarray | pd.Series,
    tol: float = 1e-6,
    name: str = "weights",
) -> np.ndarray:
    """Raise if weights do not sum to 1.0 within tolerance."""
    w = np.asarray(weights, dtype=float)
    total = w.sum()
    if abs(total - 1.0) > tol:
        raise ValueError(
            f"'{name}' must sum to 1.0 (got {total:.6f}, diff={abs(total - 1.0):.2e})"
        )
    return w


def require_positive(value: float, name: str) -> float:
    """Raise if *value* is not positive."""
    if value <= 0:
        raise ValueError(f"'{name}' must be positive, got {value}")
    return value


def require_confidence_level(confidence: float, name: str = "confidence") -> float:
    """Raise if *confidence* is not in (0, 1)."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"'{name}' must be in (0, 1), got {confidence}")
    return confidence


def require_min_observations(
    n: int,
    minimum: int,
    name: str = "returns",
) -> None:
    """Raise if there are fewer than *minimum* observations."""
    if n < minimum:
        raise ValueError(
            f"'{name}' has only {n} observations; need at least {minimum}."
        )


def validate_returns_frame(
    returns: pd.DataFrame,
    name: str = "returns",
    min_obs: int = 30,
) -> pd.DataFrame:
    """
    Combined guard for a returns DataFrame:
    - Must be a non-empty DataFrame
    - Must have a DatetimeIndex
    - Must have at least *min_obs* rows after dropping all-NaN columns
    """
    require_dataframe(returns, name)
    require_datetime_index(returns, name)
    returns = require_no_all_nan_columns(returns, name)
    require_min_observations(len(returns), min_obs, name)
    return returns
