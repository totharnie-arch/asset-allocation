"""
Config loader: YAML → typed frozen dataclasses.

Usage
-----
    from src.utils.config import load_config
    cfg = load_config()          # reads config/parameters.yaml + config/universe.yaml
    print(cfg.objectives.target_real_return_pct)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# ─── Project root ─────────────────────────────────────────────────────────────
# config/ lives two levels above this file: src/utils/config.py → src/ → project root
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PARAMS_PATH = _PROJECT_ROOT / "config" / "parameters.yaml"
_UNIVERSE_PATH = _PROJECT_ROOT / "config" / "universe.yaml"


# ─── Dataclasses (one per top-level YAML section) ─────────────────────────────

@dataclass(frozen=True)
class DataConfig:
    cache_max_age_hours: int = 18
    history_start: str = "2005-01-01"
    return_frequency: str = "D"


@dataclass(frozen=True)
class InflationConfig:
    fred_series: str = "CPIAUCSL"
    cache_file: str = "data/raw/cpi_aucsl.parquet"


@dataclass(frozen=True)
class ObjectivesConfig:
    target_real_return_pct: float = 4.5
    cvar_lambda: float = 1.0


@dataclass(frozen=True)
class StressPeriod:
    name: str
    start: str
    end: str


@dataclass(frozen=True)
class StressLossConfig:
    cvar_confidence: float = 0.99
    cdar_confidence: float = 0.95
    stress_periods: tuple[StressPeriod, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RiskConfig:
    trading_days_per_year: int = 252
    mar: float = 0.0
    rolling_windows: dict[str, int] = field(
        default_factory=lambda: {"short": 21, "medium": 63, "long": 252}
    )


@dataclass(frozen=True)
class CovarianceConfig:
    default_estimator: str = "ledoit_wolf"
    ewm_halflife: int = 126
    condition_number_warn: float = 1000.0


@dataclass(frozen=True)
class ReportingConfig:
    output_dir: str = "data/outputs"
    decimal_places: int = 4


@dataclass(frozen=True)
class AppConfig:
    """Top-level typed configuration.  All modules receive this object."""

    data: DataConfig
    inflation: InflationConfig
    objectives: ObjectivesConfig
    stress_loss: StressLossConfig
    risk: RiskConfig
    covariance: CovarianceConfig
    reporting: ReportingConfig
    project_root: Path = field(default_factory=lambda: _PROJECT_ROOT)

    @property
    def fred_api_key(self) -> str | None:
        """Optional FRED API key from environment (provides rate-limit headroom)."""
        return os.environ.get("FRED_API_KEY")


@dataclass(frozen=True)
class AssetEntry:
    ticker: str
    name: str
    category: str
    weight_min: float
    weight_max: float


@dataclass(frozen=True)
class UniverseConfig:
    assets: tuple[AssetEntry, ...]
    category_bounds: dict[str, dict[str, float]]

    def tickers(self, exclude_benchmark: bool = True) -> list[str]:
        """Return all tickers, optionally excluding the Benchmark category."""
        return [
            a.ticker
            for a in self.assets
            if not (exclude_benchmark and a.category == "Benchmark")
        ]

    def benchmark_ticker(self) -> str | None:
        """Return the first Benchmark category ticker (risk-free rate proxy)."""
        for a in self.assets:
            if a.category == "Benchmark":
                return a.ticker
        return None


# ─── Loader helpers ───────────────────────────────────────────────────────────

def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _build_data_config(raw: dict) -> DataConfig:
    d = raw.get("data", {})
    return DataConfig(
        cache_max_age_hours=d.get("cache_max_age_hours", 18),
        history_start=d.get("history_start", "2005-01-01"),
        return_frequency=d.get("return_frequency", "D"),
    )


def _build_inflation_config(raw: dict) -> InflationConfig:
    d = raw.get("inflation", {})
    return InflationConfig(
        fred_series=d.get("fred_series", "CPIAUCSL"),
        cache_file=d.get("cache_file", "data/raw/cpi_aucsl.parquet"),
    )


def _build_objectives_config(raw: dict) -> ObjectivesConfig:
    d = raw.get("objectives", {})
    return ObjectivesConfig(
        target_real_return_pct=float(d.get("target_real_return_pct", 4.5)),
        cvar_lambda=float(d.get("cvar_lambda", 1.0)),
    )


def _build_stress_loss_config(raw: dict) -> StressLossConfig:
    d = raw.get("stress_loss", {})
    periods = tuple(
        StressPeriod(name=p["name"], start=str(p["start"]), end=str(p["end"]))
        for p in d.get("stress_periods", [])
    )
    return StressLossConfig(
        cvar_confidence=float(d.get("cvar_confidence", 0.99)),
        cdar_confidence=float(d.get("cdar_confidence", 0.95)),
        stress_periods=periods,
    )


def _build_risk_config(raw: dict) -> RiskConfig:
    d = raw.get("risk", {})
    return RiskConfig(
        trading_days_per_year=int(d.get("trading_days_per_year", 252)),
        mar=float(d.get("mar", 0.0)),
        rolling_windows=d.get("rolling_windows", {"short": 21, "medium": 63, "long": 252}),
    )


def _build_covariance_config(raw: dict) -> CovarianceConfig:
    d = raw.get("covariance", {})
    return CovarianceConfig(
        default_estimator=d.get("default_estimator", "ledoit_wolf"),
        ewm_halflife=int(d.get("ewm_halflife", 126)),
        condition_number_warn=float(d.get("condition_number_warn", 1000.0)),
    )


def _build_reporting_config(raw: dict) -> ReportingConfig:
    d = raw.get("reporting", {})
    return ReportingConfig(
        output_dir=d.get("output_dir", "data/outputs"),
        decimal_places=int(d.get("decimal_places", 4)),
    )


def _build_universe_config(raw: dict) -> UniverseConfig:
    assets = tuple(
        AssetEntry(
            ticker=str(a["ticker"]),
            name=a["name"],
            category=a["category"],
            weight_min=float(a.get("weight_min", 0.0)),
            weight_max=float(a.get("weight_max", 1.0)),
        )
        for a in raw.get("assets", [])
    )
    return UniverseConfig(
        assets=assets,
        category_bounds=raw.get("category_bounds", {}),
    )


# ─── Strategic Analysis Dataclasses ──────────────────────────────────────────

@dataclass(frozen=True)
class BlendedAsset:
    """A named asset that is itself a weighted blend of ETF proxies."""

    name: str
    allocation: float          # portfolio-level weight (used for baseline equity/bonds)
    blend: dict[str, float]    # {ticker: weight} — normalized to 1.0 internally
    smoothing_alpha: float     # Geltner (1993) smoothing parameter; 0 = no smoothing


@dataclass(frozen=True)
class BaselineConfig:
    """60/40 baseline: equity leg + bond leg."""

    equity: BlendedAsset
    bonds: BlendedAsset


@dataclass(frozen=True)
class StrategicAnalysisConfig:
    """Full config for the alternative asset class sweep and 3-asset MVO."""

    baseline: BaselineConfig
    alternative_classes: tuple[BlendedAsset, ...]


# ─── Public API ───────────────────────────────────────────────────────────────

def load_config(
    params_path: Path | None = None,
) -> AppConfig:
    """
    Load ``config/parameters.yaml`` and return a typed :class:`AppConfig`.

    Parameters
    ----------
    params_path:
        Override path to parameters YAML (defaults to ``config/parameters.yaml``
        relative to the project root).
    """
    path = Path(params_path) if params_path else _PARAMS_PATH
    raw = _load_yaml(path)
    return AppConfig(
        data=_build_data_config(raw),
        inflation=_build_inflation_config(raw),
        objectives=_build_objectives_config(raw),
        stress_loss=_build_stress_loss_config(raw),
        risk=_build_risk_config(raw),
        covariance=_build_covariance_config(raw),
        reporting=_build_reporting_config(raw),
        project_root=path.parent.parent,
    )


def load_universe(universe_path: Path | None = None) -> UniverseConfig:
    """
    Load ``config/universe.yaml`` and return a typed :class:`UniverseConfig`.
    """
    path = Path(universe_path) if universe_path else _UNIVERSE_PATH
    raw = _load_yaml(path)
    return _build_universe_config(raw)


def load_strategic_config(universe_path: Path | None = None) -> StrategicAnalysisConfig:
    """
    Load ``pension_baseline`` and ``alternative_classes`` from ``config/universe.yaml``
    and return a typed :class:`StrategicAnalysisConfig`.

    Parameters
    ----------
    universe_path:
        Override path to universe YAML (defaults to ``config/universe.yaml``
        relative to the project root).
    """
    path = Path(universe_path) if universe_path else _UNIVERSE_PATH
    raw = _load_yaml(path)

    pb = raw.get("pension_baseline", {})
    eq_raw = pb.get("equity", {})
    bd_raw = pb.get("bonds", {})

    equity = BlendedAsset(
        name="Equity",
        allocation=float(eq_raw.get("allocation", 0.60)),
        blend={str(k): float(v) for k, v in eq_raw.get("blend", {}).items()},
        smoothing_alpha=float(eq_raw.get("smoothing_alpha", 0.0)),
    )
    bonds = BlendedAsset(
        name="Bonds",
        allocation=float(bd_raw.get("allocation", 0.40)),
        blend={str(k): float(v) for k, v in bd_raw.get("blend", {}).items()},
        smoothing_alpha=float(bd_raw.get("smoothing_alpha", 0.0)),
    )
    baseline = BaselineConfig(equity=equity, bonds=bonds)

    alternatives = tuple(
        BlendedAsset(
            name=str(a["name"]),
            allocation=0.0,  # allocation is fixed at 10% during the sweep
            blend={str(k): float(v) for k, v in a.get("blend", {}).items()},
            smoothing_alpha=float(a.get("smoothing_alpha", 0.0)),
        )
        for a in raw.get("alternative_classes", [])
    )

    return StrategicAnalysisConfig(baseline=baseline, alternative_classes=alternatives)
