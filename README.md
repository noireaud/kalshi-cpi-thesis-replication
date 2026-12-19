# Forecasting US Inflation with Prediction Markets: Evidence from Kalshi

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25421191.svg)](https://doi.org/10.5281/zenodo.25421191)

Replication package for the MSc in Finance Master's Thesis by **Ian Monin** (HEC Lausanne, University of Lausanne), supervised by **Prof. Marc-Aurèle Divernois**.

## Overview

This repository contains the data files and sequential Python scripts needed to reproduce all empirical tables, statistical tests, and publication figures in the thesis (Chapters 3–4 and Appendices I–III).

The empirical sample covers all **493 settled Kalshi headline month-over-month (MoM) CPI binary contracts** (`KXCPI` / legacy `CPI`) spanning reference months June 2021 through July 2026 (BLS release dates July 2021 through August 2026):

- **Contract-level calibration sample:** `N = 461` actively traded binary contracts across 62 monthly event tickers (`N = 451` strictly within the 57 official multi-strike BLS releases).
- **Primary official-release sample:** `N = 57` monthly multi-strike ladders from November 10, 2021 (`CPI-21OCT`) to August 12, 2026 (`CPI-26JUL`), excluding four early single-strike pilot markets (July–October 2021) and the cancelled October 2025 CPI report (`CPI-25OCT`).
- **Standard-schedule robustness sample:** `N = 55` releases excluding the two autumn 2025 federal-shutdown schedule exceptions (`CPI-25SEP` delayed to October 24, 2025; `CPI-25NOV` released December 18, 2025 as a combined two-month change).

## Repository Contents

| File | Role |
|---|---|
| `kalshi_KXCPI_settled_markets.csv` | Raw settled Kalshi CPI binary market archive (`493` contracts) |
| `01_collapse_kalshi_distributions.py` | Step 1: Contract-level calibration metrics and monotonic discrete PMF recovery on the `0.1%` BLS grid |
| `01_kalshi_contract_level_calibration.csv` | Output of Step 1 (`461` traded binary contracts) |
| `01_kalshi_monthly_distributions.csv` | Output of Step 1 (`58` multi-strike monthly implied distributions) |
| `02_build_master_macro_asset_dataset.py` | Step 2: Merges monthly distributions with official BLS CPI prints, economist consensus medians, maturity regimes, and `yfinance` multi-asset Open/Close returns |
| `02_master_thesis_dataset.csv` | Output of Step 2 (`58` monthly ladders, `57` official releases, `10` financial benchmarks + `60/40` portfolio) |
| `03_run_econometric_and_portfolio_analysis.py` | Step 3: Executes all econometric regressions, hypothesis tests, and appendix diagnostics |
| `03_thesis_tables_output.txt` | Reference output log of Step 3 reproducing Tables 3.1, 4.1–4.6, and Appendices I–III |
| `04_generate_publication_figures.py` | Step 4: Generates Figures 3.1 and 4.1–4.5 (300-DPI PNG and vector PDF in `figures/`) |
| `requirements.txt` | Python package dependencies matching Appendix III.2 (Table III.2) |
| `CITATION.cff` | Machine-readable academic citation metadata (supported by GitHub and Zenodo) |
| `LICENSE` | MIT License for the replication code |

## Software Environment

The reference results in the thesis and in `03_thesis_tables_output.txt` were generated using **Python 3.12.7** (Windows 11) with:

- `numpy==1.26.4`
- `pandas==2.2.2`
- `scipy==1.13.1`
- `statsmodels==0.14.2`
- `matplotlib` (`>=3.8`) and `yfinance` (`>=0.2.40`)

### Installation

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing All Results

Run the four scripts sequentially from the repository root:

```bash
python 01_collapse_kalshi_distributions.py
python 02_build_master_macro_asset_dataset.py
python 03_run_econometric_and_portfolio_analysis.py
python 04_generate_publication_figures.py
```

> **Note on `yfinance` market data:** Running `02_build_master_macro_asset_dataset.py` requires an internet connection to query historical Open/Close ETF prices (`SPY`, `QQQ`, `IWM`, `XLRE`, `TLT`, `IEF`, `SHY`, `TIP`, `GLD`, `^VIX`) via Yahoo Finance. To reproduce all tables and figures completely offline from the archived master dataset, run Steps `03` and `04` directly.

## Mapping to Thesis Tables and Figures

| Thesis Element | Description | Generating Script |
|---|---|---|
| Figure 3.1 | Discrete implied PMF extraction (`KXCPI-26MAR`) | `04_generate_publication_figures.py` |
| Table 3.1 | Descriptive statistics (`N = 57`) | `03_run_econometric_and_portfolio_analysis.py` |
| Table 4.1 & Figure 4.1 | Contract-level calibration, Brier Skill Score, Mincer–Zarnowitz OLS (`N = 461`) | Scripts `03` & `04` |
| Table 4.2 | Point-forecast accuracy comparison & `0.1%` grid alignment (`N = 57`) | `03_run_econometric_and_portfolio_analysis.py` |
| Table 4.3 & Figure 4.2 | Market maturity regimes & strike-breadth depth regressions | Scripts `03` & `04` |
| Table 4.4 & Figure 4.3 | Fair–Shiller (1990) forecast encompassing across regimes | Scripts `03` & `04` |
| Table 4.5, Figures 4.4–4.5 | Cross-asset event-study regressions (Overnight Gap vs. Full Day) | Scripts `03` & `04` |
| Table 4.6 | Pre-release implied uncertainty ($\sigma_{\text{Kalshi},t}$) & VIX reactions | `03_run_econometric_and_portfolio_analysis.py` |
| Appendix I (Tables I.1–I.2) | Higher-order PMF moments & `N = 55` shutdown-schedule robustness | `03_run_econometric_and_portfolio_analysis.py` |
| Appendix II (Tables II.1–II.3) | Monthly Mincer–Zarnowitz, continuous liquidity, and bivariate joint OLS | `03_run_econometric_and_portfolio_analysis.py` |
| Appendix III (Tables III.1–III.2) | Exploratory `100%` `60/40` binary overlay diagnostic & environment metadata | `03_run_econometric_and_portfolio_analysis.py` |

## Archival Citation

The archival release (`v1.0.0`) accompanying the Master's thesis is permanently preserved on Zenodo:

- **Zenodo DOI:** [10.5281/zenodo.25421191](https://doi.org/10.5281/zenodo.25421191)
- **GitHub Repository:** https://github.com/noireaud/kalshi-cpi-thesis-replication

## License

The replication code in this repository is released under the [MIT License](LICENSE). Underlying data originate from public Kalshi settled market records, US Bureau of Labor Statistics CPI-U releases, published Wall Street consensus calendars, and Yahoo Finance historical market prices.
