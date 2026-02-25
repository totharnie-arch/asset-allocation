"""
Risk Parity Optimizer — Phase 2 stub.

Equalises risk contributions across all assets.
"""

from __future__ import annotations


class RiskParityOptimizer:
    """
    Risk Parity portfolio construction.

    Phase 2 stub — raises NotImplementedError until implemented.
    """

    def __init__(self, cfg=None, universe=None):
        self.cfg = cfg
        self.universe = universe

    def optimize(self, cov_matrix):
        """
        Compute risk-parity weights from covariance matrix.

        Parameters
        ----------
        cov_matrix: pd.DataFrame — annualised covariance matrix

        Returns
        -------
        pd.Series — risk-parity weights indexed by ticker
        """
        raise NotImplementedError("Phase 2 deliverable.")
