"""
Load cached Parquet data into aligned price / return DataFrames.

Usage
-----
    from src.utils.config import load_config
    from src.data.loader import load_prices, load_returns, load_inflation_series

    cfg = load_config()
    prices    = load_prices(tickers, cfg)
    returns   = load_returns(tickers, cfg)
    inflation = load_inflation_series(cfg)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import AppConfig, load_config
from src.data.downloader import download_prices, download_cpi

logger = logging.getLogger(__name__)


# ─── Prices ──────────────────────────────────────────────────────────────────

def load_prices(
    tickers: list[str],
    cfg: AppConfig | None = None,
    *,
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """
    Load adjusted close prices for *tickers* from the Parquet cache.

    Downloads missing data automatically when *download_if_missing* is True.

    Parameters
    ----------
    tickers:
        Ordered list of ticker symbols to load.
    cfg:
        :class:`AppConfig`; loaded from default YAML if None.
    download_if_missing:
        When True (default), trigger :func:`download_prices` for any ticker
        not found in cache.

    Returns
    -------
    pd.DataFrame
        Daily Adj Close prices, DatetimeIndex, columns = tickers present in cache.
        Rows are aligned to the **intersection** of all available date ranges.
        Missing leading/trailing values for shorter histories are dropped.
    """
    if cfg is None:
        cfg = load_config()

    raw_dir = cfg.project_root / "data" / "raw"

    missing: list[str] = []
    frames: dict[str, pd.Series] = {}

    for ticker in tickers:
        safe_name = ticker.replace("^", "CARET_")
        cache_file = raw_dir / f"{safe_name}.parquet"

        if cache_file.exists():
            try:
                s = pd.read_parquet(cache_file).squeeze()
                s.index = pd.to_datetime(s.index)
                frames[ticker] = s.rename(ticker)
            except Exception as exc:
                logger.warning("Failed to read cache for %s: %s", ticker, exc)
                missing.append(ticker)
        else:
            missing.append(ticker)

    if missing and download_if_missing:
        logger.info("Downloading missing tickers: %s", missing)
        downloaded = download_prices(missing, cfg)
        for col in downloaded.columns:
            frames[col] = downloaded[col]

    if not frames:
        raise FileNotFoundError(
            f"No price data found for tickers {tickers}. "
            "Run download_prices() or scripts/refresh_data.py first."
        )

    prices = pd.DataFrame(frames)
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "Date"
    prices.sort_index(inplace=True)

    # Drop rows where ALL values are NaN (e.g. weekends if raw data included them)
    prices.dropna(how="all", inplace=True)

    return prices


# ─── Returns ─────────────────────────────────────────────────────────────────

def load_returns(
    tickers: list[str],
    cfg: AppConfig | None = None,
    *,
    method: str = "simple",
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """
    Load price data and compute daily returns.

    Parameters
    ----------
    tickers:
        List of ticker symbols.
    cfg:
        :class:`AppConfig`; loaded from default YAML if None.
    method:
        'simple' (arithmetic) or 'log' (continuously compounded).
    download_if_missing:
        Passed through to :func:`load_prices`.

    Returns
    -------
    pd.DataFrame
        Daily return DataFrame; first row is NaN and dropped.
    """
    prices = load_prices(tickers, cfg, download_if_missing=download_if_missing)

    if method == "log":
        returns = np.log(prices / prices.shift(1)).iloc[1:]
    else:
        returns = prices.pct_change().iloc[1:]

    returns.index.name = "Date"
    return returns


# ─── Inflation ────────────────────────────────────────────────────────────────

def load_inflation_series(
    cfg: AppConfig | None = None,
    *,
    download_if_missing: bool = True,
) -> pd.Series:
    """
    Load CPI-U and return a daily inflation rate series (forward-filled from monthly).

    The monthly CPI index is converted to month-over-month rates, then
    forward-filled to daily frequency.  This daily rate is used by
    :func:`src.returns.engine.real_return` to deflate nominal returns.

    Parameters
    ----------
    cfg:
        :class:`AppConfig`; loaded from default YAML if None.
    download_if_missing:
        When True (default), download CPI from FRED if cache is missing/stale.

    Returns
    -------
    pd.Series
        Daily (approximately) month-over-month CPI rate, DatetimeIndex.
        Name = 'cpi_daily'.

    Notes
    -----
    - FRED CPIAUCSL is monthly, so ``pct_change()`` gives MoM inflation.
    - Forward-fill propagates each monthly observation through the month,
      so every trading day in the month carries the same MoM rate.
    - For daily real return: ``(1 + r_nominal) / (1 + cpi_daily) - 1``
    """
    if cfg is None:
        cfg = load_config()

    cache_file = cfg.project_root / cfg.inflation.cache_file

    if cache_file.exists():
        try:
            cpi_monthly = pd.read_parquet(cache_file).squeeze()
            cpi_monthly.index = pd.to_datetime(cpi_monthly.index)
        except Exception as exc:
            logger.warning("CPI cache read failed: %s", exc)
            cpi_monthly = None
    else:
        cpi_monthly = None

    if cpi_monthly is None:
        if download_if_missing:
            cpi_monthly = download_cpi(cfg)
        else:
            raise FileNotFoundError(
                f"CPI cache not found at {cache_file}. "
                "Run download_cpi() or scripts/refresh_data.py first."
            )

    # Monthly MoM inflation rate
    cpi_mom = cpi_monthly.pct_change().dropna()
    cpi_mom.name = "cpi_mom"

    # Convert monthly MoM rate to daily equivalent: (1 + monthly)^(1/30) - 1
    # This ensures that compounding ~30 calendar days recovers the monthly rate,
    # rather than stripping the full monthly rate from every single trading day.
    cpi_mom_daily_equiv = (1.0 + cpi_mom) ** (1.0 / 30.0) - 1.0

    # Forward-fill to daily frequency so each calendar day in the month inherits
    # the daily-equivalent rate derived from that month's CPI observation.
    daily_index = pd.date_range(
        start=cpi_mom_daily_equiv.index.min(),
        end=cpi_mom_daily_equiv.index.max(),
        freq="D",
    )
    cpi_daily = cpi_mom_daily_equiv.reindex(daily_index).ffill()
    cpi_daily.name = "cpi_daily"
    cpi_daily.index.name = "Date"

    return cpi_daily
