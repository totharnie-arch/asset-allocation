# Asset Allocation Advisory Tool

A rigorous, presentation-ready Python tool for institutional asset allocation analysis. Built for senior management of large investment funds, this tool provides data-driven insights for portfolio construction and risk management.

## Project Structure

```
asset-allocation/
├── src/                    # Core library (editable install: pip install -e .)
│   ├── data/               # Market data download, caching, and loading
│   ├── returns/            # Return calculation engine (nominal + real)
│   ├── risk/               # Risk statistics (Vol, Sharpe, CVaR-99, CDaR-95, ...)
│   ├── optimization/       # Phase 2: MVO, Risk Parity, Black-Litterman
│   ├── scenarios/          # Phase 3: Historical, factor, Monte Carlo scenarios
│   ├── reporting/          # Phase 4: Charts, tables, PDF/Excel output
│   └── utils/              # Config, dates, validation helpers
├── config/
│   ├── universe.yaml       # Asset class → ticker mapping + weight bounds
│   └── parameters.yaml     # Risk params, objectives, cache settings
├── data/
│   ├── raw/                # Parquet cache from yfinance + FRED
│   ├── processed/          # Cleaned, aligned series
│   └── outputs/            # CSVs, Excel, PDFs
├── notebooks/              # Jupyter notebooks for interactive analysis
├── scripts/
│   ├── verify_setup.py     # End-to-end smoke test — run first
│   └── refresh_data.py     # Scheduled data refresh
└── tests/                  # Pytest unit tests
```

## Investment Objectives

1. **Maximize Real Returns** — nominal return minus CPI-U inflation (FRED)
2. **Minimize Stress Loss** — CVaR-99 (primary) and CDaR-95 (secondary diagnostic)

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Editable install (eliminates sys.path hacks in notebooks)
pip install -e .

# 4. Run verification smoke test
python scripts/verify_setup.py
```

## Asset Universe

29 ETF proxies covering:
- **Equities**: US (SPY, QQQ, IWM, USMV), Developed ex-US (EFA), EM (EEM, EMXC)
- **Fixed Income**: Treasuries (SHY, IEF, TLT), TIPS, IG/HY Corp, EM Debt
- **Real Assets**: REITs, Infrastructure, Commodities, Gold, Natural Resources, Farmland, Timber
- **Alternatives**: Managed Futures, Merger Arb, Risk Parity, Hedge Funds, PE, Private Credit
- **Benchmark**: 13-week T-Bill (^IRX) as risk-free rate

## Phase Roadmap

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 1 | Data + Risk Foundations | **Active** |
| 2 | Portfolio Optimization (MVO, Risk Parity, Black-Litterman) | Stub |
| 3 | Scenario Analysis (historical, factor shocks, Monte Carlo) | Stub |
| 4 | Senior Management Reporting (charts, tables, PDF/Excel) | Stub |

## Key Design Decisions

- **Parquet cache** (`pyarrow`): 10-50x smaller than CSV, preserves dtypes. 18-hour freshness window.
- **Ledoit-Wolf covariance** (`sklearn`): Institutional standard, numerically stable with 22+ assets.
- **Config-driven** (`pyyaml` + dataclasses): All parameters in YAML; no hardcoded values in `.py` files.
- **Editable install**: Clean imports across all notebooks without `sys.path` hacks.
- **FRED CPI-U**: Official monthly CPI series, forward-filled to daily for real return calculation.

## Configuration

All asset tickers are defined **only** in `config/universe.yaml`. Risk parameters, objectives, and cache settings live in `config/parameters.yaml`.

Optional environment variable:
```
FRED_API_KEY=your_key_here   # Provides rate-limit headroom for FRED data
```
