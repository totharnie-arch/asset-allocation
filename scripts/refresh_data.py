"""
refresh_data.py — Scheduled data refresh for all universe tickers + CPI.

Usage
-----
    python scripts/refresh_data.py              # refresh stale files only
    python scripts/refresh_data.py --force      # force re-download everything
    python scripts/refresh_data.py --tickers SPY IEF GLD  # specific tickers

Schedule this script via Task Scheduler (Windows) or cron (Linux/macOS)
to run before market open each trading day.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("refresh_data")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Refresh asset price and CPI data caches.")
    p.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if cache is fresh.",
    )
    p.add_argument(
        "--tickers",
        nargs="+",
        metavar="TICKER",
        help="Subset of tickers to refresh (default: entire universe).",
    )
    p.add_argument(
        "--no-cpi",
        action="store_true",
        help="Skip CPI download.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    from src.utils.config import load_config, load_universe
    from src.data.universe import AssetUniverse
    from src.data.downloader import download_prices, download_cpi

    cfg = load_config()
    uni = AssetUniverse(load_universe())

    tickers = args.tickers if args.tickers else uni.all_tickers()

    logger.info("Starting data refresh for %d tickers (force=%s)", len(tickers), args.force)
    t0 = time.time()

    # ── Prices ────────────────────────────────────────────────────────────────
    try:
        prices = download_prices(tickers, cfg, force_refresh=args.force)
        logger.info(
            "Prices refreshed: %d tickers, %d rows, %.1fs",
            len(prices.columns),
            len(prices),
            time.time() - t0,
        )
    except Exception as exc:
        logger.error("Price refresh failed: %s", exc)
        return 1

    # ── CPI ───────────────────────────────────────────────────────────────────
    if not args.no_cpi:
        try:
            cpi = download_cpi(cfg, force_refresh=args.force)
            logger.info("CPI refreshed: %d monthly observations", len(cpi))
        except Exception as exc:
            logger.warning("CPI refresh failed: %s", exc)

    logger.info("Data refresh complete in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
