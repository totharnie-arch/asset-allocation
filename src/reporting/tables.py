"""Table Formatter — Phase 4 stub."""

from __future__ import annotations


class TableFormatter:
    """
    Formats risk/return summary tables for Excel and PDF output.

    Phase 4 stub.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg

    def format_summary(self, summary_df):
        raise NotImplementedError("Phase 4 deliverable.")

    def to_excel(self, *args, **kwargs):
        raise NotImplementedError("Phase 4 deliverable.")
