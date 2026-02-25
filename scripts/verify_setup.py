"""
verify_setup.py — End-to-end smoke test for the Asset Allocation Advisory Tool.

Run from the project root:
    python scripts/verify_setup.py

Steps
-----
1. Check all critical imports
2. Load AppConfig from YAML
3. Download prices for 5 representative tickers (SPY, IEF, VNQ, DBMF, GLD)
4. Compute nominal + real annualised returns
5. Compute full risk summary table (CVaR-99, CDaR-95, Sharpe, etc.)
6. Compute Ledoit-Wolf covariance matrix + condition number
7. Save risk summary CSV to data/outputs/verify_setup_risk_summary.csv
8. Print "SETUP VERIFICATION: PASSED" if all steps succeed

Exit codes: 0 = PASSED, 1 = FAILED
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

# ── Ensure project root on path ────────────────────────────────────────────────
_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

_VERIFY_TICKERS = ["SPY", "IEF", "VNQ", "DBMF", "GLD"]
_OUTPUT_CSV = _project_root / "data" / "outputs" / "verify_setup_risk_summary.csv"


def sep(label: str = "") -> None:
    width = 70
    if label:
        pad = (width - len(label) - 2) // 2
        print(f"\n{'─' * pad} {label} {'─' * pad}")
    else:
        print("─" * width)


def step(n: int, description: str) -> None:
    print(f"\n[Step {n}] {description}")


def ok(msg: str = "") -> None:
    print(f"  ✓  {msg}" if msg else "  ✓  OK")


def fail(msg: str) -> None:
    print(f"  ✗  FAILED: {msg}")


def run_verification() -> bool:
    passed = True

    sep("ASSET ALLOCATION ADVISORY TOOL — SETUP VERIFICATION")

    # ── Step 1: Imports ───────────────────────────────────────────────────────
    step(1, "Checking critical imports …")
    required_packages = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("yfinance", "yfinance"),
        ("sklearn", "scikit-learn"),
        ("pyarrow", "pyarrow"),
        ("yaml", "pyyaml"),
        ("seaborn", "seaborn"),
        ("scipy", "scipy"),
        ("matplotlib", "matplotlib"),
        ("plotly", "plotly"),
        ("openpyxl", "openpyxl"),
        ("pandas_datareader", "pandas_datareader"),
    ]

    for module_name, pip_name in required_packages:
        try:
            __import__(module_name)
            ok(f"{module_name} ({pip_name})")
        except ImportError as e:
            fail(f"Cannot import '{module_name}' — run: pip install {pip_name}")
            fail(str(e))
            passed = False

    if not passed:
        return False

    # ── Step 2: Load AppConfig ────────────────────────────────────────────────
    step(2, "Loading AppConfig from config/parameters.yaml …")
    try:
        from src.utils.config import load_config, load_universe
        cfg = load_config()
        uni_cfg = load_universe()
        ok(f"target_real_return_pct = {cfg.objectives.target_real_return_pct}%")
        ok(f"cvar_confidence        = {cfg.stress_loss.cvar_confidence}")
        ok(f"cdar_confidence        = {cfg.stress_loss.cdar_confidence}")
        ok(f"default_cov_estimator  = {cfg.covariance.default_estimator}")
        ok(f"universe assets        = {len(uni_cfg.assets)} (incl. benchmark)")
    except Exception as e:
        fail(f"Config load failed: {e}")
        traceback.print_exc()
        return False

    # ── Step 3: AssetUniverse ─────────────────────────────────────────────────
    step(3, "Building AssetUniverse …")
    try:
        from src.data.universe import AssetUniverse
        universe = AssetUniverse(uni_cfg)
        ok(repr(universe))
        ok(f"Benchmark ticker: {universe.benchmark_ticker()}")
    except Exception as e:
        fail(str(e))
        traceback.print_exc()
        return False

    # ── Step 4: Download prices ───────────────────────────────────────────────
    step(4, f"Downloading/loading prices for: {_VERIFY_TICKERS} …")
    try:
        from src.data.downloader import download_prices
        prices = download_prices(_VERIFY_TICKERS, cfg)
        ok(f"Prices loaded: {prices.shape[0]} rows × {prices.shape[1]} tickers")
        ok(f"Date range: {prices.index[0].date()} → {prices.index[-1].date()}")
        print(f"\n  Sample (last 3 rows):\n{prices.tail(3).to_string()}\n")
    except Exception as e:
        fail(str(e))
        traceback.print_exc()
        return False

    # ── Step 5: CPI / Inflation ───────────────────────────────────────────────
    step(5, "Downloading CPI-U from FRED …")
    try:
        from src.data.downloader import download_cpi
        from src.data.loader import load_inflation_series
        cpi_monthly = download_cpi(cfg)
        cpi_daily = load_inflation_series(cfg)
        ok(f"CPI monthly: {len(cpi_monthly)} observations")
        ok(f"CPI daily (ffill): {len(cpi_daily)} rows, last = {cpi_daily.iloc[-1]:.6f}")
    except Exception as e:
        print(f"  ⚠  CPI download failed: {e}")
        print("     Continuing without real-return metrics …")
        cpi_daily = None

    # ── Step 6: Returns ───────────────────────────────────────────────────────
    step(6, "Computing nominal + real returns …")
    try:
        from src.returns.engine import simple_returns, annualized_return, real_return, annualized_real_return

        ret = simple_returns(prices)
        ann_nom = annualized_return(ret, cfg)
        ok("Nominal annualised returns:")
        for ticker, r in ann_nom.items():
            print(f"     {ticker:6s}: {r:+.2%}")

        if cpi_daily is not None:
            real_ret = real_return(ret, cpi_daily)
            ann_real = annualized_real_return(real_ret, cfg)
            ok("Real annualised returns (after CPI-U):")
            for ticker, r in ann_real.items():
                print(f"     {ticker:6s}: {r:+.2%}")

    except Exception as e:
        fail(str(e))
        traceback.print_exc()
        return False

    # ── Step 7: Risk summary table ────────────────────────────────────────────
    step(7, "Computing risk summary table (CVaR-99, CDaR-95, …) …")
    try:
        from src.risk.statistics import summary_table

        import pandas as pd
        table = summary_table(ret, cpi_daily=cpi_daily, cfg=cfg)
        ok("Risk summary table:")
        print()
        with pd.option_context("display.float_format", "{:.4f}".format, "display.max_columns", 20):
            print(table.to_string())
        print()
    except Exception as e:
        fail(str(e))
        traceback.print_exc()
        return False

    # ── Step 8: Covariance matrix ─────────────────────────────────────────────
    step(8, "Computing Ledoit-Wolf covariance matrix …")
    try:
        from src.risk.covariance import estimate_covariance, condition_number
        import numpy as np

        cov = estimate_covariance(ret, cfg)
        cn = condition_number(cov)
        ok(f"Covariance matrix: {cov.shape[0]}×{cov.shape[1]}")
        if cn > cfg.covariance.condition_number_warn:
            print(f"  ⚠  Condition number = {cn:.0f} (WARNING: > {cfg.covariance.condition_number_warn:.0f} — ill-conditioned)")
        else:
            ok(f"Condition number = {cn:.1f} (well-conditioned)")

    except Exception as e:
        fail(str(e))
        traceback.print_exc()
        return False

    # ── Step 9: Save outputs ──────────────────────────────────────────────────
    step(9, f"Saving risk summary to {_OUTPUT_CSV.relative_to(_project_root)} …")
    try:
        _OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(_OUTPUT_CSV)
        ok(f"Saved → {_OUTPUT_CSV}")
    except Exception as e:
        fail(str(e))
        return False

    # ── Summary ───────────────────────────────────────────────────────────────
    sep()
    print("\n" + "=" * 70)
    print("  SETUP VERIFICATION: PASSED")
    print("=" * 70)
    print("\nNext step: open notebooks/01_data_exploration.ipynb\n")
    return True


if __name__ == "__main__":
    success = run_verification()
    sys.exit(0 if success else 1)
