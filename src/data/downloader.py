"""
Market data download with Parquet caching.

Data sources
------------
- **Prices** : yfinance (Adj Close, daily)
- **CPI-U**  : FRED via pandas_datareader (CPIAUCSL)

Cache policy
------------
Each Parquet file is re-downloaded if its mtime is older than
``cfg.data.cache_max_age_hours`` (default 18 h).

Usage
-----
    from src.utils.config import load_config
    from src.data.downloader import download_prices, download_cpi

    cfg = load_config()
    prices = download_prices(["SPY", "IEF", "GLD"], cfg)
    cpi    = download_cpi(cfg)
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.utils.config import AppConfig, load_config

logger = logging.getLogger(__name__)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _cache_path(cfg: AppConfig, filename: str) -> Path:
    """Resolve a path inside data/raw/ relative to the project root."""
    return cfg.project_root / "data" / "raw" / filename


def _is_stale(path: Path, max_age_hours: float) -> bool:
    """Return True if *path* does not exist or is older than *max_age_hours*."""
    if not path.exists():
        return True
    age_hours = (time.time() - path.stat().st_mtime) / 3600
    return age_hours > max_age_hours


def _ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# ─── Price download ───────────────────────────────────────────────────────────

def download_prices(
    tickers: list[str],
    cfg: AppConfig | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Download adjusted close prices for *tickers* from yfinance.

    Results are cached per-ticker as Parquet in ``data/raw/<TICKER>.parquet``.
    A composite file ``data/raw/prices_combined.parquet`` is written with all
    tickers for fast bulk loading.

    Parameters
    ----------
    tickers:
        List of yfinance ticker symbols.
    cfg:
        :class:`AppConfig`; loaded from default YAML if None.
    force_refresh:
        If True, ignore cache freshness and re-download.

    Returns
    -------
    pd.DataFrame
        Adj Close prices with DatetimeIndex, one column per ticker.
        Columns that fail to download are silently dropped with a warning.
    """
    if cfg is None:
        cfg = load_config()

    max_age = cfg.data.cache_max_age_hours
    start = cfg.data.history_start

    frames: dict[str, pd.Series] = {}

    for ticker in tickers:
        safe_name = ticker.replace("^", "CARET_")
        cache_file = _cache_path(cfg, f"{safe_name}.parquet")

        if not force_refresh and not _is_stale(cache_file, max_age):
            logger.info("Cache hit: %s", cache_file)
            try:
                series = pd.read_parquet(cache_file).squeeze()
                frames[ticker] = series
                continue
            except Exception as exc:
                logger.warning("Cache read failed for %s: %s — re-downloading", ticker, exc)

        logger.info("Downloading %s from %s …", ticker, start)
        try:
            raw = yf.download(
                ticker,
                start=start,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if raw.empty:
                logger.warning("No data returned for %s — skipping.", ticker)
                continue

            # yfinance may return MultiIndex columns; flatten
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            close = raw["Close"].rename(ticker)
            close.index = pd.to_datetime(close.index)

            _ensure_dir(cache_file)
            close.to_frame().to_parquet(cache_file)
            frames[ticker] = close
            logger.info("Cached %s (%d rows) → %s", ticker, len(close), cache_file)

        except Exception as exc:
            logger.warning("Download failed for %s: %s — skipping.", ticker, exc)

    if not frames:
        raise RuntimeError("No price data downloaded for any ticker.")

    prices = pd.DataFrame(frames)
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "Date"

    # Write combined cache
    combined_path = _cache_path(cfg, "prices_combined.parquet")
    _ensure_dir(combined_path)
    prices.to_parquet(combined_path)
    logger.info("Written combined price cache (%d tickers, %d rows)", len(prices.columns), len(prices))

    return prices


# ─── CPI / Inflation download ─────────────────────────────────────────────────

def download_cpi(
    cfg: AppConfig | None = None,
    force_refresh: bool = False,
) -> pd.Series:
    """
    Download CPI-U (CPIAUCSL) from FRED via pandas_datareader.

    Returns a monthly Series of raw CPI index values.  Forward-filling to
    daily frequency is handled in :func:`src.data.loader.load_inflation_series`.

    The FRED_API_KEY environment variable is used when present to gain
    rate-limit headroom (not required for this public series).

    Parameters
    ----------
    cfg:
        :class:`AppConfig`; loaded from default YAML if None.
    force_refresh:
        If True, ignore cache freshness and re-download.

    Returns
    -------
    pd.Series
        Monthly CPI index values with DatetimeIndex (frequency: MS).
    """
    if cfg is None:
        cfg = load_config()

    cache_file = cfg.project_root / cfg.inflation.cache_file
    max_age = cfg.data.cache_max_age_hours

    if not force_refresh and not _is_stale(cache_file, max_age):
        logger.info("Cache hit: %s", cache_file)
        try:
            return pd.read_parquet(cache_file).squeeze().rename("CPIAUCSL")
        except Exception as exc:
            logger.warning("CPI cache read failed: %s — re-downloading", exc)

    logger.info("Downloading CPI-U (CPIAUCSL) from FRED …")
    try:
        import pandas_datareader.data as web

        api_key = cfg.fred_api_key
        kwargs: dict = {}
        if api_key:
            kwargs["api_key"] = api_key

        series_name = cfg.inflation.fred_series
        raw = web.get_data_fred(series_name, start=cfg.data.history_start, **kwargs)
        cpi = raw[series_name].dropna()
        cpi.index = pd.to_datetime(cpi.index)
        cpi.name = "CPIAUCSL"

        _ensure_dir(cache_file)
        cpi.to_frame().to_parquet(cache_file)
        logger.info("Cached CPI-U (%d months) → %s", len(cpi), cache_file)
        return cpi

    except Exception as exc:
        raise RuntimeError(
            f"Failed to download CPI-U from FRED: {exc}\n"
            "Check your internet connection or set FRED_API_KEY env var."
        ) from exc
