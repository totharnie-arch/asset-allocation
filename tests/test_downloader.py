"""
Tests for src/data/downloader.py

Run with: pytest tests/test_downloader.py -v
"""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.utils.config import load_config
from src.data.downloader import _is_stale, _cache_path


# ── _is_stale ────────────────────────────────────────────────────────────────

def test_is_stale_missing_file(tmp_path):
    """Non-existent file is always stale."""
    path = tmp_path / "nonexistent.parquet"
    assert _is_stale(path, max_age_hours=18) is True


def test_is_stale_fresh_file(tmp_path):
    """Freshly created file is not stale."""
    path = tmp_path / "fresh.parquet"
    path.write_text("x")
    assert _is_stale(path, max_age_hours=18) is False


def test_is_stale_old_file(tmp_path):
    """File with mtime older than threshold is stale."""
    path = tmp_path / "old.parquet"
    path.write_text("x")
    # Backdate mtime by 20 hours
    old_mtime = time.time() - 20 * 3600
    import os
    os.utime(path, (old_mtime, old_mtime))
    assert _is_stale(path, max_age_hours=18) is True


# ── _cache_path ───────────────────────────────────────────────────────────────

def test_cache_path_returns_path_in_raw_dir():
    cfg = load_config()
    result = _cache_path(cfg, "SPY.parquet")
    assert result.parts[-1] == "SPY.parquet"
    assert "raw" in result.parts


# ── download_prices (mocked) ──────────────────────────────────────────────────

def _make_fake_yf_data(ticker: str, n: int = 100) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({"Close": range(100, 100 + n)}, index=idx)


def test_download_prices_creates_parquet(tmp_path, monkeypatch):
    """download_prices should write a per-ticker Parquet file."""
    cfg = load_config()
    # Override project root so cache writes to tmp_path
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)

    fake_prices = _make_fake_yf_data("SPY")

    with patch("src.data.downloader.yf.download", return_value=fake_prices):
        # Monkeypatch _cache_path to use tmp_path
        from src.data import downloader as dl

        original_cache_path = dl._cache_path
        dl._cache_path = lambda cfg, name: raw_dir / name

        from src.data.downloader import download_prices
        result = download_prices(["SPY"], cfg, force_refresh=True)

        dl._cache_path = original_cache_path

    assert "SPY" in result.columns
    assert len(result) == 100


def test_download_prices_skips_empty_response(tmp_path):
    """Tickers returning empty DataFrames are silently skipped."""
    cfg = load_config()

    with patch("src.data.downloader.yf.download", return_value=pd.DataFrame()):
        from src.data.downloader import download_prices
        with pytest.raises(RuntimeError, match="No price data"):
            download_prices(["FAKE_TICKER_XYZ"], cfg, force_refresh=True)
