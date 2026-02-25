"""Historical Scenario Engine — Phase 3 stub."""

from __future__ import annotations


class HistoricalScenarioEngine:
    """
    Replay historical stress periods on a given portfolio.
    Computes SPML (Stress-Period Max Loss) across configured crisis windows.

    Phase 3 stub.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg

    def run(self, weights, returns):
        """Run all configured stress scenarios (Phase 3 stub)."""
        raise NotImplementedError("Phase 3 deliverable.")
