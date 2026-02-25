"""
AssetUniverse registry — reads config/universe.yaml.

Usage
-----
    from src.utils.config import load_config, load_universe
    from src.data.universe import AssetUniverse

    cfg = load_config()
    uni = AssetUniverse(load_universe())
    print(uni.tickers())
    print(uni.tickers_by_category("Equities"))
"""

from __future__ import annotations

from src.utils.config import AssetEntry, UniverseConfig, load_universe


class AssetUniverse:
    """
    Provides structured access to the asset universe defined in universe.yaml.

    All ticker lookups go through this class so no ticker strings are
    hardcoded in analytical modules.
    """

    def __init__(self, config: UniverseConfig | None = None) -> None:
        self._config: UniverseConfig = config if config is not None else load_universe()
        self._by_ticker: dict[str, AssetEntry] = {
            a.ticker: a for a in self._config.assets
        }

    # ── Accessors ─────────────────────────────────────────────────────────────

    def tickers(self, exclude_benchmark: bool = True) -> list[str]:
        """Return all tickers, optionally excluding the Benchmark category."""
        return self._config.tickers(exclude_benchmark=exclude_benchmark)

    def all_tickers(self) -> list[str]:
        """Return ALL tickers including benchmark."""
        return [a.ticker for a in self._config.assets]

    def benchmark_ticker(self) -> str | None:
        """Return the risk-free rate ticker (e.g. '^IRX')."""
        return self._config.benchmark_ticker()

    def tickers_by_category(self, category: str) -> list[str]:
        """Return tickers belonging to *category*."""
        return [a.ticker for a in self._config.assets if a.category == category]

    def categories(self) -> list[str]:
        """Return unique category names in definition order."""
        seen: set[str] = set()
        result: list[str] = []
        for a in self._config.assets:
            if a.category not in seen:
                seen.add(a.category)
                result.append(a.category)
        return result

    def get(self, ticker: str) -> AssetEntry:
        """Return the :class:`AssetEntry` for *ticker* (raises KeyError if absent)."""
        try:
            return self._by_ticker[ticker]
        except KeyError:
            raise KeyError(f"Ticker '{ticker}' not found in universe.") from None

    def weight_bounds(self, exclude_benchmark: bool = True) -> list[tuple[float, float]]:
        """
        Return a list of (min, max) weight tuples in the same order as
        :meth:`tickers`, suitable for SciPy optimizers.
        """
        tickers = self.tickers(exclude_benchmark=exclude_benchmark)
        return [(self._by_ticker[t].weight_min, self._by_ticker[t].weight_max) for t in tickers]

    def category_bounds(self) -> dict[str, dict[str, float]]:
        """Return category-level allocation bounds from universe config."""
        return self._config.category_bounds

    def __len__(self) -> int:
        return len(self._config.assets)

    def __repr__(self) -> str:
        n = len(self.tickers())
        cats = self.categories()
        return f"AssetUniverse({n} assets across {len(cats)} categories: {cats})"
