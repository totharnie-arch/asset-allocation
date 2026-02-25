"""
Black-Litterman Optimizer — Phase 2 stub.

Blends market equilibrium returns with investor views.
"""

from __future__ import annotations


class BlackLittermanOptimizer:
    """
    Black-Litterman model.

    Phase 2 stub — raises NotImplementedError until implemented.
    """

    def __init__(self, cfg=None, universe=None):
        self.cfg = cfg
        self.universe = universe

    def compute_bl_returns(self, market_weights, cov_matrix, views=None):
        """
        Compute Black-Litterman posterior expected returns.

        Parameters
        ----------
        market_weights: pd.Series — market capitalisation weights
        cov_matrix: pd.DataFrame — covariance matrix
        views: dict | None — investor views {ticker: expected_return}

        Returns
        -------
        pd.Series — posterior expected returns
        """
        raise NotImplementedError("Phase 2 deliverable.")

    def optimize(self, market_weights, cov_matrix, views=None):
        """Full BL optimization (Phase 2 stub)."""
        raise NotImplementedError("Phase 2 deliverable.")
