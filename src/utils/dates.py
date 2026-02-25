"""
Business-day and frequency helpers.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

Frequency = Literal["D", "W", "M", "Q", "Y"]


def to_business_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Filter a DatetimeIndex to business days only."""
    return index[index.dayofweek < 5]


def resample_prices(
    prices: pd.DataFrame,
    frequency: Frequency = "M",
) -> pd.DataFrame:
    """
    Resample a daily price DataFrame to end-of-period prices.

    Parameters
    ----------
    prices:
        Daily Close price DataFrame (rows=dates, columns=tickers).
    frequency:
        Target frequency: 'W'=weekly, 'M'=monthly, 'Q'=quarterly, 'Y'=annual.
    """
    return prices.resample(frequency).last()


def align_to_common_index(
    *frames: pd.DataFrame | pd.Series,
    method: Literal["inner", "outer"] = "inner",
    fill: bool = True,
) -> list[pd.DataFrame | pd.Series]:
    """
    Align multiple DataFrames / Series to a common DatetimeIndex.

    Parameters
    ----------
    *frames:
        DataFrames or Series with DatetimeIndex.
    method:
        'inner' = intersection of all indices (no NaN rows added).
        'outer' = union of all indices (forward-fill if fill=True).
    fill:
        If True and method='outer', forward-fill after reindexing.
    """
    if not frames:
        return []

    indices = [f.index for f in frames]
    if method == "inner":
        common = indices[0]
        for idx in indices[1:]:
            common = common.intersection(idx)
    else:
        common = indices[0]
        for idx in indices[1:]:
            common = common.union(idx)
        common = common.sort_values()

    result = []
    for f in frames:
        reindexed = f.reindex(common)
        if fill and method == "outer":
            reindexed = reindexed.ffill()
        result.append(reindexed)
    return result


def date_range_for_period(period_name: str, stress_periods: list[dict]) -> tuple[str, str] | None:
    """
    Look up (start, end) for a named stress period from parameters config.

    Parameters
    ----------
    period_name:
        Name as defined in config stress_periods list.
    stress_periods:
        List of dicts with 'name', 'start', 'end' keys.
    """
    for p in stress_periods:
        name = p.name if hasattr(p, "name") else p["name"]
        if name == period_name:
            start = p.start if hasattr(p, "start") else p["start"]
            end = p.end if hasattr(p, "end") else p["end"]
            return str(start), str(end)
    return None


def trading_days_between(start: str | pd.Timestamp, end: str | pd.Timestamp) -> int:
    """Return the approximate number of trading days between two dates."""
    idx = pd.bdate_range(start=start, end=end)
    return len(idx)
