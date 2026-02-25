#!/usr/bin/env python
"""
Phase 1 — Alternative Asset Class Sweep
========================================

Sweeps 11 alternative asset classes as a 10% sleeve added to a diversified
60/40 pension baseline.  Selects the single best alternative by Sharpe
improvement, with CVaR-95 as tiebreaker.

Baseline
--------
  Equity  60% : SPY 60% | EFA 25% | EEM 15%
  Bonds   40% : IEF 50% | TIP 25% | LQD 25%

Alternative sleeve test
-----------------------
  54% equity + 36% bond + 10% alternative  (portfolio weights sum to 1)

Outputs
-------
  data/outputs/alternative_sweep_results.csv

Usage
-----
  cd C:\\Users\\Testing\\asset-allocation
  .venv\\Scripts\\python scripts/phase1_alternative_sweep.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so ``from src.xxx`` imports work
# regardless of the working directory the script is launched from.
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from src.data.loader import load_inflation_series, load_returns
from src.returns.engine import annualized_real_return, real_return
from src.returns.smoothing import apply_smoothing, blend_returns
from src.risk.statistics import (
    cdar,
    cvar,
    max_drawdown,
    sharpe_ratio,
    stress_period_loss,
    volatility,
)
from src.utils.config import load_config, load_strategic_config


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _portfolio_metrics(port_returns: pd.Series, cpi_daily: pd.Series, cfg) -> dict:
    """Compute the standard set of risk/return metrics for a single portfolio."""
    real_ret = real_return(port_returns, cpi_daily)
    return {
        "Ann. Real Return": annualized_real_return(real_ret, cfg),
        "Ann. Volatility": volatility(port_returns, cfg),
        "Sharpe Ratio": sharpe_ratio(port_returns, cfg=cfg),
        # cvar/cdar return POSITIVE loss magnitudes; store as-is for clarity
        "CVaR-95": cvar(port_returns, confidence=0.95),
        "CDaR-95": cdar(port_returns, confidence=0.95),
        "Max Drawdown": max_drawdown(port_returns),
        "n_days": int(len(port_returns)),
    }


def _build_alt_composite(returns: pd.DataFrame, alt) -> pd.Series:
    """Blend + smooth a single alternative asset class."""
    raw = blend_returns(returns, alt.blend)
    return apply_smoothing(raw, alt.smoothing_alpha)


# ─── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 72)
    print("Phase 1 — Alternative Asset Class Sweep")
    print("=" * 72)

    # 1. Load configs
    cfg = load_config()
    scfg = load_strategic_config()

    # 2. Collect all required tickers (deduplicated)
    all_tickers: set[str] = set()
    all_tickers.update(scfg.baseline.equity.blend)
    all_tickers.update(scfg.baseline.bonds.blend)
    for alt in scfg.alternative_classes:
        all_tickers.update(alt.blend)

    tickers_sorted = sorted(all_tickers)
    print(f"\nTickers required ({len(tickers_sorted)}): {tickers_sorted}")
    print("Downloading / loading from cache …")

    returns = load_returns(tickers_sorted, cfg)
    cpi_daily = load_inflation_series(cfg)

    print(f"Price data: {len(returns)} trading days "
          f"({returns.index[0].date()} → {returns.index[-1].date()}), "
          f"{len(returns.columns)} tickers")

    # 3. Build equity and bond composites (no smoothing)
    equity = blend_returns(returns, scfg.baseline.equity.blend)
    bond = blend_returns(returns, scfg.baseline.bonds.blend)

    print(f"\nEquity composite : {len(equity)} days "
          f"({equity.index[0].date()} → {equity.index[-1].date()})")
    print(f"Bond composite   : {len(bond)} days "
          f"({bond.index[0].date()} → {bond.index[-1].date()})")

    # 4. Build baseline (60/40) on the equity/bond intersection
    base_df = pd.concat([equity.rename("equity"), bond.rename("bond")], axis=1).dropna()
    eq_w = scfg.baseline.equity.allocation   # 0.60
    bd_w = scfg.baseline.bonds.allocation    # 0.40
    baseline_returns = eq_w * base_df["equity"] + bd_w * base_df["bond"]
    baseline_returns.name = "60/40 Baseline"

    base_metrics = _portfolio_metrics(baseline_returns, cpi_daily, cfg)
    print(f"\nBaseline 60/40 : {len(baseline_returns)} days")
    print(f"  Ann. Real Return : {base_metrics['Ann. Real Return']:+.2%}")
    print(f"  Sharpe Ratio     : {base_metrics['Sharpe Ratio']:.4f}")
    print(f"  CVaR-95          : {base_metrics['CVaR-95']:.4f}  "
          f"(expected daily loss in worst 5% of days)")

    # 5 & 6. Sweep all 11 alternatives
    print("\n" + "-" * 72)
    print(f"{'Alternative':<28} {'α':>5} {'Days':>6} {'Sharpe':>7} {'ΔSharpe':>8} "
          f"{'ΔCVaR-95':>10}")
    print("-" * 72)

    results: list[dict] = []
    portfolios: dict[str, pd.Series] = {"60/40 Baseline": baseline_returns}

    for alt in scfg.alternative_classes:
        try:
            alt_comp = _build_alt_composite(returns, alt)
        except ValueError as exc:
            print(f"  SKIP {alt.name}: {exc}")
            continue

        # Align equity, bond, alternative on their common date range
        combo = pd.concat(
            [equity.rename("equity"), bond.rename("bond"), alt_comp.rename("alt")],
            axis=1,
        ).dropna()

        if len(combo) < 252:
            print(f"  SKIP {alt.name}: only {len(combo)} days (< 252)")
            continue

        # Portfolio: 54% equity + 36% bond + 10% alternative
        port = 0.54 * combo["equity"] + 0.36 * combo["bond"] + 0.10 * combo["alt"]
        port.name = alt.name

        metrics = _portfolio_metrics(port, cpi_daily, cfg)

        # Compute deltas vs baseline restricted to the SAME date window
        # so we compare like-for-like (e.g. shorter alt history)
        base_sub = pd.concat(
            [equity.rename("equity"), bond.rename("bond")], axis=1
        ).dropna()
        base_sub = base_sub.reindex(combo.index).dropna()
        if base_sub.empty:
            print(f"  SKIP {alt.name}: no baseline overlap")
            continue
        base_port = eq_w * base_sub["equity"] + bd_w * base_sub["bond"]
        base_sub_metrics = _portfolio_metrics(base_port, cpi_daily, cfg)

        delta_sharpe = metrics["Sharpe Ratio"] - base_sub_metrics["Sharpe Ratio"]
        # CVaR-95 stored as positive loss magnitude
        # Δ < 0 means alternative REDUCES expected tail loss (better)
        delta_cvar = metrics["CVaR-95"] - base_sub_metrics["CVaR-95"]

        row = {
            "Alternative": alt.name,
            "Smoothing α": alt.smoothing_alpha,
            "Date Start": combo.index[0].date(),
            "n Days": len(combo),
            "Ann. Real Return": metrics["Ann. Real Return"],
            "Ann. Volatility": metrics["Ann. Volatility"],
            "Sharpe Ratio": metrics["Sharpe Ratio"],
            "CVaR-95": metrics["CVaR-95"],
            "CDaR-95": metrics["CDaR-95"],
            "Max Drawdown": metrics["Max Drawdown"],
            "Δ Sharpe": delta_sharpe,
            "Δ CVaR-95": delta_cvar,
        }
        results.append(row)
        portfolios[alt.name] = port

        print(
            f"  {alt.name:<26} {alt.smoothing_alpha:>5.2f} {len(combo):>6} "
            f"{metrics['Sharpe Ratio']:>7.4f} {delta_sharpe:>+8.4f} "
            f"{delta_cvar:>+10.4f}"
        )

    if not results:
        print("ERROR: No valid alternatives found. Check ticker data.")
        sys.exit(1)

    results_df = pd.DataFrame(results).sort_values("Δ Sharpe", ascending=False)

    # 7. Build full ranked table (baseline first, then alternatives)
    baseline_row = {
        "Alternative": "60/40 Baseline",
        "Smoothing α": 0.0,
        "Date Start": baseline_returns.index[0].date(),
        "n Days": len(baseline_returns),
        "Ann. Real Return": base_metrics["Ann. Real Return"],
        "Ann. Volatility": base_metrics["Ann. Volatility"],
        "Sharpe Ratio": base_metrics["Sharpe Ratio"],
        "CVaR-95": base_metrics["CVaR-95"],
        "CDaR-95": base_metrics["CDaR-95"],
        "Max Drawdown": base_metrics["Max Drawdown"],
        "Δ Sharpe": 0.0,
        "Δ CVaR-95": 0.0,
    }
    all_results = pd.concat(
        [pd.DataFrame([baseline_row]), results_df], ignore_index=True
    )

    print("\n" + "=" * 72)
    print("TOP 5 ALTERNATIVES BY Δ SHARPE")
    print("=" * 72)
    display_cols = ["Alternative", "Sharpe Ratio", "Δ Sharpe", "Δ CVaR-95",
                    "Ann. Real Return", "n Days"]
    print(results_df.head(5)[display_cols].to_string(index=False, float_format="{:+.4f}".format))

    # 8. Stress period analysis on top 3 + baseline
    print("\n" + "=" * 72)
    print("STRESS PERIOD ANALYSIS  (Top 3 alternatives + Baseline)")
    print("  metric: cumulative return over each crisis window")
    print("=" * 72)

    top3_names = results_df.head(3)["Alternative"].tolist()
    stress_series = {"60/40 Baseline": baseline_returns}
    for name in top3_names:
        if name in portfolios:
            stress_series[name] = portfolios[name]

    stress_df = pd.DataFrame(stress_series)
    stress_results = stress_period_loss(stress_df, cfg.stress_loss.stress_periods)
    if not stress_results.empty:
        # stress_results has MultiIndex (period, ticker), columns: worst_day, cumulative_return
        # Unstack to get portfolios as columns; show cumulative return table
        try:
            cum_table = stress_results["cumulative_return"].unstack("ticker")
            print(cum_table.to_string(float_format="{:.2%}".format))
        except Exception:
            print(stress_results.to_string(float_format="{:.2%}".format))
    else:
        print("  (no stress period data available)")

    # 9. Save CSV
    output_dir = _ROOT / "data" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "alternative_sweep_results.csv"
    all_results.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # 10. Print winner
    winner = results_df.iloc[0]
    print("\n" + "=" * 72)
    print("WINNER — Best Alternative to Add to 60/40")
    print("=" * 72)
    print(f"  Alternative       : {winner['Alternative']}")
    print(f"  Smoothing α       : {winner['Smoothing α']:.2f}")
    print(f"  Data window       : {winner['Date Start']}  ({int(winner['n Days'])} days)")
    print(f"  Ann. Real Return  : {winner['Ann. Real Return']:+.2%}")
    print(f"  Sharpe Ratio      : {winner['Sharpe Ratio']:.4f}")
    print(f"  Δ Sharpe vs 60/40 : {winner['Δ Sharpe']:+.4f}")
    print(f"  Δ CVaR-95 vs 60/40: {winner['Δ CVaR-95']:+.4f}  "
          f"({'lower tail risk' if winner['Δ CVaR-95'] < 0 else 'higher tail risk'})")
    print(f"\n→ Run scripts/phase2_optimal_3asset.py for MVO optimization.")
    print("=" * 72)


if __name__ == "__main__":
    main()
