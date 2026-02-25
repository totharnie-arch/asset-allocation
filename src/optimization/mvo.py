"""
Mean-Variance Optimization (MVO) — Phase 2 stub.

Objective (Phase 2): maximize E[real_return] - lambda * CVaR_99
Subject to:
  - sum(w) == 1
  - weight_min <= w_i <= weight_max  (per asset from universe.yaml)
  - category bounds (from universe.yaml)
"""

from __future__ import annotations


class MeanVarianceOptimizer:
    """
    MVO optimizer with CVaR-99 regularisation.

    Phase 2 stub — raises NotImplementedError until implemented.
    """

    def __init__(self, cfg=None, universe=None):
        self.cfg = cfg
        self.universe = universe

    def optimize(self, returns, cov_matrix, cpi_daily=None):
        """
        Compute optimal portfolio weights.

        Parameters
        ----------
        returns: pd.DataFrame — daily returns for investable universe
        cov_matrix: pd.DataFrame — covariance matrix (Ledoit-Wolf recommended)
        cpi_daily: pd.Series | None — daily CPI rate for real return objective

        Returns
        -------
        pd.Series — optimal weights indexed by ticker
        """
        raise NotImplementedError(
            "MVO optimizer is a Phase 2 deliverable. "
            "See src/optimization/mvo.py for the planned implementation."
        )

    def efficient_frontier(self, returns, cov_matrix, n_points=50):
        """Compute the efficient frontier (Phase 2 stub)."""
        raise NotImplementedError("Phase 2 deliverable.")
