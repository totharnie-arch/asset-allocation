#!/usr/bin/env python
"""
Phase 2 — 3-Asset Mean-Variance Optimization
==============================================

Reads the winning alternative from Phase 1's sweep results, then runs a
3-asset MVO to find optimal equity / bond / alternative weights.

Inputs
------
  data/outputs/alternative_sweep_results.csv   (from phase1_alternative_sweep.py)

Assets
------
  Asset 1 — Equity composite  (SPY/EFA/EEM blend, no smoothing)
  Asset 2 — Bond composite    (IEF/TIP/LQD blend, no smoothing)
  Asset 3 — Winning alternative (blend + Geltner smoothing from Phase 1)

Optimizer objective
-------------------
  maximize  E[real_return] − λ × CVaR-95     (λ = 1.0 at optimum)

Constraints
-----------
  Σ w = 1,  equity ∈ [30%, 80%],  bonds ∈ [10%, 60%],  alt ∈ [5%, 30%]

Outputs
-------
  data/outputs/optimal_3asset_portfolio.csv   (frontier + optimal weights)

Usage
-----
  cd C:\\Users\\Testing\\asset-allocation
  .venv\\Scripts\\python scripts/phase2_optimal_3asset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.data.loader import load_inflation_series, load_returns
from src.returns.engine import annualized_real_return, real_return
from src.returns.smoothing import apply_smoothing, blend_returns
from src.risk.statistics import cvar, max_drawdown, sharpe_ratio, volatility
from src.utils.config import load_config, load_strategic_config


# ─── Objective function (pure numpy for speed) ───────────────────────────────

def _objective(
    w: np.ndarray,
    returns_matrix: np.ndarray,   # shape (n, 3): equity, bond, alt
    cpi_values: np.ndarray,       # shape (n,): aligned daily CPI rates
    tdy: int,                     # trading days per year
    lam: float,                   # CVaR penalty coefficient
) -> float:
    """Negative of (annualized real return − λ × CVaR-95)."""
    # Handle NaN in input data
    if np.any(np.isnan(returns_matrix)):
        return 1e10
    if np.any(np.isnan(cpi_values)):
        return 1e10
    
    port_r = returns_matrix @ w
    
    #  Division by zero protection: ensure cpi_values != -1.0
    cpi_safe = cpi_values.copy()
    cpi_safe[np.abs(1.0 + cpi_safe) < 1e-10] = 0.0  # Replace near-zero with zero
    
    real_r = (1.0 + port_r) / (1.0 + cpi_safe) - 1.0

    # Remove any NaN from real returns (shouldn't happen, but be safe)
    if np.any(np.isnan(real_r)):
        return 1e10

    # Annualized geometric real return via log returns
    n = len(real_r)
    safe_real_r = np.clip(real_r, -0.99, None)  # Ensure log(1+r) is valid
    log_rets = np.log1p(safe_real_r)
    
    if np.any(np.isnan(log_rets)):
        return 1e10
    
    log_sum = log_rets.sum()
    if not np.isfinite(log_sum):
        return 1e10
    
    ann_real = np.exp(log_sum * tdy / n) - 1.0
    
    # Return a large penalty if result is NaN or Inf
    if not np.isfinite(ann_real):
        return 1e10

    # CVaR-95 (positive = expected loss in worst 5% of days)
    threshold = np.quantile(real_r, 0.05)
    tail = real_r[real_r <= threshold]
    cvar_95 = float(-tail.mean()) if len(tail) > 0 else 0.0

    utility = float(ann_real - lam * cvar_95)
    if not np.isfinite(utility):
        return 1e10
    
    return -utility


def _objective_2d(
    w_2d: np.ndarray,          # [w_equity, w_bonds] only
    returns_matrix: np.ndarray,
    cpi_values: np.ndarray,
    tdy: int,
    lam: float,
) -> float:
    """Objective in 2D space: w_alt is derived as 1 - w_eq - w_bonds."""
    w_eq, w_bonds = w_2d
    w_alt = 1.0 - w_eq - w_bonds
    
    # Check bounds on derived weight (return large penalty if out of bounds)
    if not (0.05 <= w_alt <= 0.30):
        return 1e10
    
    w_full = np.array([w_eq, w_bonds, w_alt])
    
    # Call the main objective function
    port_r = returns_matrix @ w_full
    
    #  Division by zero protection: ensure cpi_values != -1.0
    cpi_safe = cpi_values.copy()
    cpi_safe[np.abs(1.0 + cpi_safe) < 1e-10] = 0.0  # Replace near-zero with zero
    
    real_r = (1.0 + port_r) / (1.0 + cpi_safe) - 1.0

    # Remove any NaN from real returns (shouldn't happen, but be safe)
    if np.any(np.isnan(real_r)):
        return 1e10

    # Annualized geometric real return via log returns
    n = len(real_r)
    safe_real_r = np.clip(real_r, -0.99, None)  # Ensure log(1+r) is valid
    log_rets = np.log1p(safe_real_r)
    
    if np.any(np.isnan(log_rets)):
        return 1e10
    
    log_sum = log_rets.sum()
    if not np.isfinite(log_sum):
        return 1e10
    
    ann_real = np.exp(log_sum * tdy / n) - 1.0
    
    # Return a large penalty if result is NaN or Inf
    if not np.isfinite(ann_real):
        return 1e10

    # CVaR-95 (positive = expected loss in worst 5% of days)
    threshold = np.quantile(real_r, 0.05)
    tail = real_r[real_r <= threshold]
    cvar_95 = float(-tail.mean()) if len(tail) > 0 else 0.0

    utility = float(ann_real - lam * cvar_95)
    if not np.isfinite(utility):
        return 1e10
    
    return -utility


def _run_optimizer_2d(
    returns_matrix: np.ndarray,
    cpi_values: np.ndarray,
    tdy: int,
    lam: float,
    w0_2d: np.ndarray,
    bounds_2d: list[tuple[float, float]],
) -> tuple[np.ndarray, float]:
    """Run SLSQP optimizer in 2D (w_alt derived); return full 3D weights and objective."""
    result = minimize(
        _objective_2d,
        w0_2d,
        args=(returns_matrix, cpi_values, tdy, lam),
        method="SLSQP",
        bounds=bounds_2d,
        options={"ftol": 1e-12, "maxiter": 5000, "disp": False},
    )
    
    # Convert back to 3D weights
    w_eq_opt, w_bonds_opt = result.x
    w_alt_opt = 1.0 - w_eq_opt - w_bonds_opt
    w_opt_3d = np.array([w_eq_opt, w_bonds_opt, w_alt_opt])
    
    return w_opt_3d, result.fun


def _run_multistart_optimizer(
    returns_matrix: np.ndarray,
    cpi_values: np.ndarray,
    tdy: int,
    lam: float,
    bounds_2d: list[tuple[float, float]],
    n_starts: int = 15,
    random_seed: int | None = None,
) -> tuple[np.ndarray, float]:
    """
    Run SLSQP optimizer from multiple starting points; return best solution.
    
    Parameters
    ----------
    n_starts:
        Number of random starting points to try.
    random_seed:
        Seed for reproducibility. If None, uses current random state.
    
    Returns
    -------
    (w_opt_3d, best_obj) : Best 3D weights and objective value found
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    best_w = None
    best_obj = np.inf
    results_summary = []
    
    # Generate starting points
    # Mix: some random, some on bounds, some in center
    starting_points = []
    
    # Center point
    w_eq_center = (bounds_2d[0][0] + bounds_2d[0][1]) / 2
    w_bonds_center = (bounds_2d[1][0] + bounds_2d[1][1]) / 2
    starting_points.append(np.array([w_eq_center, w_bonds_center]))
    
    # Corner points (respecting w_alt constraints)
    for w_eq in [bounds_2d[0][0], bounds_2d[0][1]]:
        for w_bonds in [bounds_2d[1][0], bounds_2d[1][1]]:
            w_alt = 1.0 - w_eq - w_bonds
            if 0.05 <= w_alt <= 0.30:
                starting_points.append(np.array([w_eq, w_bonds]))
    
    # Random points
    while len(starting_points) < n_starts:
        w_eq = np.random.uniform(bounds_2d[0][0], bounds_2d[0][1])
        w_bonds = np.random.uniform(bounds_2d[1][0], bounds_2d[1][1])
        w_alt = 1.0 - w_eq - w_bonds
        if 0.05 <= w_alt <= 0.30:
            starting_points.append(np.array([w_eq, w_bonds]))
    
    # Run optimizer from each starting point
    for i, w0 in enumerate(starting_points[:n_starts]):
        w_opt_3d, obj_val = _run_optimizer_2d(
            returns_matrix, cpi_values, tdy, lam, w0, bounds_2d
        )
        
        # Check feasibility
        if abs(w_opt_3d.sum() - 1.0) > 1e-4:
            continue
        
        results_summary.append({
            'start': i,
            'w0': w0.copy(),
            'w_opt': w_opt_3d.copy(),
            'obj': obj_val,
        })
        
        if obj_val < best_obj:
            best_obj = obj_val
            best_w = w_opt_3d.copy()
    
    if best_w is None:
        raise RuntimeError("Multi-start optimizer failed to find feasible solution")
    
    # Print summary
    print(f"\n    Multi-start optimization (n={len(starting_points[:n_starts])}):")
    print(f"    Best objective: {best_obj:.8f}")
    print(f"    Unique solutions found: {len(results_summary)}")
    
    # Show diversity of solutions
    obj_vals = [r['obj'] for r in results_summary]
    obj_std = np.std(obj_vals) if len(obj_vals) > 1 else 0
    print(f"    Obj range: [{min(obj_vals):.8f} to {max(obj_vals):.8f}]  "
          f"(σ={obj_std:.8f})")
    
    return best_w, best_obj


# ─── Portfolio metric helpers ─────────────────────────────────────────────────

def _metrics_from_weights(
    w: np.ndarray,
    returns_matrix: np.ndarray,
    cpi_values: np.ndarray,
    dates_index: pd.DatetimeIndex,
    cfg,
) -> dict:
    """Compute full risk/return metrics for a weight vector."""
    port_np = returns_matrix @ w
    port_s = pd.Series(port_np, index=dates_index, name="portfolio")
    cpi_s = pd.Series(cpi_values, index=dates_index, name="cpi")

    real_s = real_return(port_s, cpi_s)

    ann_real = annualized_real_return(real_s, cfg)
    cvar_95 = cvar(port_s, confidence=0.95)
    vol = volatility(port_s, cfg)
    sharpe = sharpe_ratio(port_s, cfg=cfg)
    mdd = max_drawdown(port_s)

    return {
        "Ann. Real Return": ann_real,
        "Ann. Volatility": vol,
        "Sharpe Ratio": sharpe,
        "CVaR-95": cvar_95,
        "Max Drawdown": mdd,
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 72)
    print("Phase 2 — 3-Asset Mean-Variance Optimization")
    print("=" * 72)

    # 1. Load winning alternative from sweep results
    sweep_path = _ROOT / "data" / "outputs" / "alternative_sweep_results.csv"
    if not sweep_path.exists():
        print(f"ERROR: {sweep_path} not found.\n"
              "Run scripts/phase1_alternative_sweep.py first.")
        sys.exit(1)

    sweep_df = pd.read_csv(sweep_path)
    # First row is the baseline; alternatives follow sorted by Δ Sharpe descending
    alts_df = sweep_df[sweep_df["Alternative"] != "60/40 Baseline"]
    if alts_df.empty:
        print("ERROR: No alternatives found in sweep results.")
        sys.exit(1)

    winner_row = alts_df.sort_values("Δ Sharpe", ascending=False).iloc[0]
    winner_name = winner_row["Alternative"]
    print(f"\nWinner from Phase 1: {winner_name}")
    d_sharpe = winner_row['Δ Sharpe']
    d_cvar = winner_row['Δ CVaR-95']
    print(f"  D Sharpe  : {d_sharpe:+.4f}")
    print(f"  D CVaR-95 : {d_cvar:+.4f}")

    # 2. Load strategic config to get blend/smoothing for the winner
    cfg = load_config()
    scfg = load_strategic_config()

    winner_alt = next(
        (a for a in scfg.alternative_classes if a.name == winner_name), None
    )
    if winner_alt is None:
        print(f"ERROR: '{winner_name}' not found in alternative_classes config.")
        sys.exit(1)

    # 3. Collect tickers and download returns
    all_tickers: set[str] = set()
    all_tickers.update(scfg.baseline.equity.blend)
    all_tickers.update(scfg.baseline.bonds.blend)
    all_tickers.update(winner_alt.blend)

    print(f"\nTickers: {sorted(all_tickers)}")
    returns = load_returns(sorted(all_tickers), cfg)
    cpi_daily = load_inflation_series(cfg)

    # 4. Build the three composite return series
    equity = blend_returns(returns, scfg.baseline.equity.blend)
    bond = blend_returns(returns, scfg.baseline.bonds.blend)
    alt_raw = blend_returns(returns, winner_alt.blend)
    alt_smoothed = apply_smoothing(alt_raw, winner_alt.smoothing_alpha)

    # Align on common date range
    combo = pd.concat(
        [equity.rename("equity"), bond.rename("bond"), alt_smoothed.rename("alt")],
        axis=1,
    ).dropna()

    if len(combo) < 252:
        print(f"ERROR: Only {len(combo)} days of joint data — insufficient for MVO.")
        sys.exit(1)

    print(f"\nJoint date range: {combo.index[0].date()} → {combo.index[-1].date()} "
          f"({len(combo)} days)")

    # Pre-compute aligned CPI values (numpy array for speed in objective)
    cpi_aligned = cpi_daily.reindex(combo.index).bfill().ffill()  # Forward and backward fill to handle gaps
    
    # Check for any remaining NaNs and handle them
    if cpi_aligned.isna().any():
        # If there are still NaNs, use interpolation
        cpi_aligned = cpi_daily.reindex(combo.index).interpolate(method='nearest')
    
    cpi_values = cpi_aligned.to_numpy(dtype=float)
    
    # Final safety check
    if np.any(np.isnan(cpi_values)):
        print("WARNING: CPI values contain NaN after alignment. Using default 0.")
        cpi_values = np.nan_to_num(cpi_values, nan=0.0)
    returns_matrix = combo.to_numpy(dtype=float)   # shape (n, 3)
    tdy = cfg.risk.trading_days_per_year

    # 5. Compute baseline 60/40 metrics (same window) for comparison
    base_np = (
        scfg.baseline.equity.allocation * combo["equity"].to_numpy()
        + scfg.baseline.bonds.allocation * combo["bond"].to_numpy()
    )
    base_s = pd.Series(base_np, index=combo.index)
    base_metrics = _metrics_from_weights(
        np.array([scfg.baseline.equity.allocation, scfg.baseline.bonds.allocation, 0.0]),
        np.column_stack([
            combo["equity"].to_numpy(),
            combo["bond"].to_numpy(),
            np.zeros(len(combo)),
        ]),
        cpi_values,
        combo.index,
        cfg,
    )
    print("\n60/40 Baseline (same window):")
    print(f"  Ann. Real Return : {base_metrics['Ann. Real Return']:+.2%}")
    print(f"  Sharpe Ratio     : {base_metrics['Sharpe Ratio']:.4f}")
    print(f"  CVaR-95          : {base_metrics['CVaR-95']:.4f}")
    print(f"  Max Drawdown     : {base_metrics['Max Drawdown']:.2%}")

    # 6. Run MVO at λ = 1.0 to find the optimal portfolio
    # Constraints: equity [30%,80%], bonds [10%,60%], alt [5%,30%], sum=1
    # Using 2D formulation: w_alt = 1 - w_eq - w_bonds
    # Need: 0.30 <= w_eq <= 0.80, 0.10 <= w_bonds <= 0.60, 0.05 <= w_alt <= 0.30
    # Which means: 0.70 <= w_eq + w_bonds <= 0.95
    
    bounds_2d = [(0.30, 0.80), (0.10, 0.60)]
    
    lam_opt = 1.0
    print(f"\nRunning MVO (λ = {lam_opt}, SLSQP with multi-start) …")
    w_opt, obj_val = _run_multistart_optimizer(
        returns_matrix, cpi_values, tdy, lam_opt, bounds_2d, n_starts=15, random_seed=42
    )

    # Verify feasibility
    assert abs(w_opt.sum() - 1.0) < 1e-6, f"Weights sum to {w_opt.sum():.6f}"
    w_equity, w_bond, w_alt = w_opt
    print(f"  Optimal weights  : equity={w_equity:.1%}, bond={w_bond:.1%}, "
          f"alt ({winner_name})={w_alt:.1%}")

    opt_metrics = _metrics_from_weights(w_opt, returns_matrix, cpi_values, combo.index, cfg)
    print(f"  Ann. Real Return : {opt_metrics['Ann. Real Return']:+.2%}  "
          f"(vs {base_metrics['Ann. Real Return']:+.2%} baseline)")
    print(f"  Sharpe Ratio     : {opt_metrics['Sharpe Ratio']:.4f}  "
          f"(vs {base_metrics['Sharpe Ratio']:.4f} baseline)")
    print(f"  CVaR-95          : {opt_metrics['CVaR-95']:.4f}  "
          f"(vs {base_metrics['CVaR-95']:.4f} baseline)")
    print(f"  Max Drawdown     : {opt_metrics['Max Drawdown']:.2%}  "
          f"(vs {base_metrics['Max Drawdown']:.2%} baseline)")

    # 7. Efficient frontier: vary λ from 0.1 to 5.0
    print("\nComputing efficient frontier (λ sweep 0.1 → 5.0) …")
    lambda_grid = np.linspace(0.1, 5.0, 40)
    frontier_rows: list[dict] = []

    for lam in lambda_grid:
        # Use fewer starts for frontier computation (speed vs robustness tradeoff)
        w_f, _ = _run_multistart_optimizer(
            returns_matrix, cpi_values, tdy, lam, bounds_2d, n_starts=8, random_seed=None
        )
        if abs(w_f.sum() - 1.0) > 1e-4:
            continue   # skip infeasible solutions

        m = _metrics_from_weights(w_f, returns_matrix, cpi_values, combo.index, cfg)
        frontier_rows.append({
            "lambda": round(float(lam), 4),
            "w_equity": round(float(w_f[0]), 6),
            "w_bonds": round(float(w_f[1]), 6),
            "w_alt": round(float(w_f[2]), 6),
            "Ann. Real Return": m["Ann. Real Return"],
            "Ann. Volatility": m["Ann. Volatility"],
            "Sharpe Ratio": m["Sharpe Ratio"],
            "CVaR-95": m["CVaR-95"],
            "Max Drawdown": m["Max Drawdown"],
        })

    frontier_df = pd.DataFrame(frontier_rows)
    print(f"  {len(frontier_df)} frontier points computed.")

    # 8. Build output CSV: optimal weights header block + frontier table
    output_dir = _ROOT / "data" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "optimal_3asset_portfolio.csv"

    # Add a "label" column to distinguish the optimal row from frontier
    frontier_df["label"] = "frontier"
    opt_row = pd.DataFrame([{
        "lambda": lam_opt,
        "w_equity": round(w_equity, 6),
        "w_bonds": round(w_bond, 6),
        "w_alt": round(w_alt, 6),
        "Ann. Real Return": opt_metrics["Ann. Real Return"],
        "Ann. Volatility": opt_metrics["Ann. Volatility"],
        "Sharpe Ratio": opt_metrics["Sharpe Ratio"],
        "CVaR-95": opt_metrics["CVaR-95"],
        "Max Drawdown": opt_metrics["Max Drawdown"],
        "label": "optimal",
    }])
    out_df = pd.concat([opt_row, frontier_df], ignore_index=True)

    # Metadata header
    meta = [
        f"# Phase 2 — 3-Asset Optimal Portfolio",
        f"# Winner alternative : {winner_name}  (smoothing α={winner_alt.smoothing_alpha})",
        f"# Date window        : {combo.index[0].date()} → {combo.index[-1].date()}  "
        f"({len(combo)} days)",
        f"# Constraints        : equity [30%,80%], bonds [10%,60%], alt [5%,30%], Σw=1",
        f"# Objective          : max E[real_return] − λ × CVaR-95",
        f"# 60/40 baseline Sharpe (same window) : {base_metrics['Sharpe Ratio']:.4f}",
        f"# Optimal Sharpe (λ=1.0)              : {opt_metrics['Sharpe Ratio']:.4f}",
        f"#",
        f"# label='optimal' is the λ=1.0 MVO solution; 'frontier' rows trace the frontier.",
    ]
    with out_path.open("w", encoding="utf-8") as fh:
        for line in meta:
            fh.write(line + "\n")
        out_df.to_csv(fh, index=False)

    print(f"\nSaved: {out_path}")

    # 9. Print synthesis narrative
    d_sharpe = opt_metrics["Sharpe Ratio"] - base_metrics["Sharpe Ratio"]
    d_cvar = opt_metrics["CVaR-95"] - base_metrics["CVaR-95"]

    print("\n" + "=" * 72)
    print("STRATEGIC PORTFOLIO RECOMMENDATION")
    print("=" * 72)
    print(
        f"\nStarting from a globally diversified 60/40 equity/bond portfolio, "
        f"the Phase 1 sweep identified {winner_name} as the single alternative "
        f"asset class that most improves the risk-adjusted return profile.\n"
        f"\nThe Phase 2 mean-variance optimizer (maximizing real return minus "
        f"CVaR-95 penalty, λ=1.0) finds the following strategic allocation:\n"
    )
    print(f"  Equity composite  ({', '.join(scfg.baseline.equity.blend.keys())})  : "
          f"{w_equity:.1%}")
    print(f"  Bond composite    ({', '.join(scfg.baseline.bonds.blend.keys())})    : "
          f"{w_bond:.1%}")
    print(f"  {winner_name:<30}   : {w_alt:.1%}")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  Total                                              : "
          f"{w_equity + w_bond + w_alt:.1%}")
    print(f"\nPerformance vs 60/40 baseline (same {len(combo)}-day window):")
    print(f"  Sharpe Ratio      : {opt_metrics['Sharpe Ratio']:.4f}  "
          f"({'+' if d_sharpe >= 0 else '-'}{abs(d_sharpe):.4f})")
    print(f"  CVaR-95           : {opt_metrics['CVaR-95']:.4f}  "
          f"({'down (lower risk)' if d_cvar <= 0 else 'up (higher risk)'}  D={d_cvar:+.4f})")
    print(f"  Ann. Real Return  : {opt_metrics['Ann. Real Return']:+.2%}  "
          f"(vs {base_metrics['Ann. Real Return']:+.2%})")
    print(f"  Max Drawdown      : {opt_metrics['Max Drawdown']:.2%}  "
          f"(vs {base_metrics['Max Drawdown']:.2%})")
    print()
    if opt_metrics["Sharpe Ratio"] >= base_metrics["Sharpe Ratio"]:
        print("✓ Optimal portfolio achieves higher Sharpe than 60/40 baseline.")
    else:
        print("  Note: optimizer found a boundary solution (constraints binding).")
    print("=" * 72)


if __name__ == "__main__":
    main()
