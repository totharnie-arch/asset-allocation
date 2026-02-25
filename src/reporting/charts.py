"""Chart Builder — Phase 4 stub."""

from __future__ import annotations


class ChartBuilder:
    """
    Generates presentation-quality charts for senior management reports.

    Planned charts:
    - Efficient frontier plot
    - Asset allocation pie/bar charts
    - Rolling risk/return time series
    - Correlation heatmaps
    - Drawdown charts
    - Scenario waterfall charts

    Phase 4 stub.
    """

    def __init__(self, cfg=None, style="seaborn-v0_8-whitegrid"):
        self.cfg = cfg
        self.style = style

    def efficient_frontier(self, *args, **kwargs):
        raise NotImplementedError("Phase 4 deliverable.")

    def drawdown_chart(self, *args, **kwargs):
        raise NotImplementedError("Phase 4 deliverable.")

    def correlation_heatmap(self, *args, **kwargs):
        raise NotImplementedError("Phase 4 deliverable.")

    def rolling_risk_return(self, *args, **kwargs):
        raise NotImplementedError("Phase 4 deliverable.")
