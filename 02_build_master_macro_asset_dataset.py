"""Step 2: Master Macroeconomic and Multi-Asset Research Dataset Construction.

Thesis:
    Forecasting US Inflation with Prediction Markets: Evidence from Kalshi
Author:
    Ian Monin, MSc in Finance, HEC Lausanne (University of Lausanne)

Description:
    1. Merges Kalshi monthly implied CPI distributions (N = 58) with official
       Bureau of Labor Statistics (BLS) headline MoM CPI-U realizations,
       Wall Street economist consensus medians, release-schedule flags
       (including autumn 2025 federal shutdown handling), and chronological
       market maturity regimes.
    2. Computes forecast errors, absolute errors, inflation surprises, and
       pre-release crowd divergence between Kalshi and consensus.
    3. Downloads split- and dividend-adjusted Open and Close prices via
       yfinance for ten financial benchmarks (SPY, QQQ, IWM, XLRE, TLT, IEF,
       SHY, TIP, GLD, and ^VIX) and computes Overnight Announcement Gap
       (Close_{t-1} -> Open_t), Intraday (Open_t -> Close_t), Full-Day
       (Close_{t-1} -> Close_t), and 60/40 portfolio returns.

Input:
    01_kalshi_monthly_distributions.csv

Output:
    02_master_thesis_dataset.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_CSV = SCRIPT_DIR / "01_kalshi_monthly_distributions.csv"
OUTPUT_CSV = SCRIPT_DIR / "02_master_thesis_dataset.csv"

# Official BLS Headline MoM CPI-U (%) and Wall Street Consensus Median (%)
# Format: event -> (actual_mom, consensus_mom, official_release_date, status)
VERIFIED_MACRO_DATA = {
    "CPI-21OCT": (0.9, 0.6, "2021-11-10", "Normal"),
    "CPI-21NOV": (0.8, 0.7, "2021-12-10", "Normal"),
    "CPI-21DEC": (0.5, 0.4, "2022-01-12", "Normal"),
    "CPI-22JAN": (0.6, 0.5, "2022-02-10", "Normal"),
    "CPI-22FEB": (0.8, 0.8, "2022-03-10", "Normal"),
    "CPI-22MAR": (1.2, 1.2, "2022-04-12", "Normal"),
    "CPI-22APR": (0.3, 0.2, "2022-05-11", "Normal"),
    "CPI-22MAY": (1.0, 0.7, "2022-06-10", "Normal"),
    "CPI-22JUN": (1.3, 1.1, "2022-07-13", "Normal"),
    "CPI-22JUL": (0.0, 0.2, "2022-08-10", "Normal"),
    "CPI-22AUG": (0.1, -0.1, "2022-09-13", "Normal"),
    "CPI-22SEP": (0.4, 0.2, "2022-10-13", "Normal"),
    "CPI-22OCT": (0.4, 0.6, "2022-11-10", "Normal"),
    "CPI-22NOV": (0.1, 0.3, "2022-12-13", "Normal"),
    "CPI-22DEC": (-0.1, 0.0, "2023-01-12", "Normal"),
    "CPI-23JAN": (0.5, 0.5, "2023-02-14", "Normal"),
    "CPI-23FEB": (0.4, 0.4, "2023-03-14", "Normal"),
    "CPI-23MAR": (0.1, 0.2, "2023-04-12", "Normal"),
    "CPI-23APR": (0.4, 0.4, "2023-05-10", "Normal"),
    "CPI-23MAY": (0.1, 0.2, "2023-06-13", "Normal"),
    "CPI-23JUN": (0.2, 0.3, "2023-07-12", "Normal"),
    "CPI-23JUL": (0.2, 0.2, "2023-08-10", "Normal"),
    "CPI-23AUG": (0.6, 0.6, "2023-09-13", "Normal"),
    "CPI-23SEP": (0.4, 0.3, "2023-10-12", "Normal"),
    "CPI-23OCT": (0.0, 0.1, "2023-11-14", "Normal"),
    "CPI-23NOV": (0.1, 0.0, "2023-12-12", "Normal"),
    "CPI-23DEC": (0.3, 0.2, "2024-01-11", "Normal"),
    "CPI-24JAN": (0.3, 0.2, "2024-02-13", "Normal"),
    "CPI-24FEB": (0.4, 0.4, "2024-03-12", "Normal"),
    "CPI-24MAR": (0.4, 0.3, "2024-04-10", "Normal"),
    "CPI-24APR": (0.3, 0.4, "2024-05-15", "Normal"),
    "CPI-24MAY": (0.0, 0.1, "2024-06-12", "Normal"),
    "CPI-24JUN": (-0.1, 0.1, "2024-07-11", "Normal"),
    "CPI-24JUL": (0.2, 0.2, "2024-08-14", "Normal"),
    "CPI-24AUG": (0.2, 0.2, "2024-09-11", "Normal"),
    "CPI-24SEP": (0.2, 0.1, "2024-10-10", "Normal"),
    "CPI-24OCT": (0.2, 0.2, "2024-11-13", "Normal"),
    "CPI-24NOV": (0.3, 0.3, "2024-12-11", "Normal"),
    "CPI-24DEC": (0.4, 0.3, "2025-01-15", "Normal"),
    "CPI-25JAN": (0.5, 0.3, "2025-02-12", "Normal"),
    "CPI-25FEB": (0.2, 0.3, "2025-03-12", "Normal"),
    "CPI-25MAR": (-0.1, 0.1, "2025-04-10", "Normal"),
    "CPI-25APR": (0.2, 0.2, "2025-05-13", "Normal"),
    "CPI-25MAY": (0.1, 0.2, "2025-06-11", "Normal"),
    "CPI-25JUN": (0.3, 0.3, "2025-07-15", "Normal"),
    "CPI-25JUL": (0.2, 0.2, "2025-08-12", "Normal"),
    # 2025-2026 BLS releases, including autumn 2025 federal shutdown schedule flags
    "CPI-25AUG": (0.4, 0.3, "2025-09-11", "Normal"),  # USDL-25-1356
    "CPI-25SEP": (
        0.3,
        0.4,
        "2025-10-24",
        "Delayed_Shutdown",
    ),  # USDL-25-1502: delayed to Oct 24, 2025
    "CPI-25OCT": (
        0.2,
        0.2,
        "2025-11-13",
        "Cancelled_Shutdown",
    ),  # Cancelled during 43-day federal shutdown
    "CPI-25NOV": (
        0.2,
        0.2,
        "2025-12-18",
        "TwoMonth_Shutdown",
    ),  # USDL-25-1584: combined 2-month change
    "CPI-25DEC": (0.3, 0.3, "2026-01-13", "Normal"),  # USDL-26-0049
    "CPI-26JAN": (0.2, 0.3, "2026-02-13", "Normal"),  # USDL-26-0186
    "CPI-26FEB": (0.3, 0.3, "2026-03-11", "Normal"),  # USDL-26-0437
    "CPI-26MAR": (0.9, 0.8, "2026-04-10", "Normal"),  # USDL-26-0609
    "CPI-26APR": (0.6, 0.5, "2026-05-12", "Normal"),  # USDL-26-0739
    "CPI-26MAY": (0.5, 0.4, "2026-06-10", "Normal"),  # USDL-26-0824
    "CPI-26JUN": (-0.4, -0.1, "2026-07-14", "Normal"),
    "CPI-26JUL": (0.1, 0.1, "2026-08-12", "Normal"),
}

# Liquid US market benchmarks downloaded via yfinance
ASSET_MAP = {
    "SPY": "spy",    # S&P 500 ETF
    "QQQ": "qqq",    # Nasdaq 100 ETF
    "IWM": "iwm",    # Russell 2000 ETF
    "XLRE": "xlre",  # Real Estate Select Sector ETF
    "TLT": "tlt",    # 20+ Year Treasury Bond ETF
    "IEF": "ief",    # 7-10 Year Treasury Bond ETF
    "SHY": "shy",    # 1-3 Year Treasury Bond ETF
    "TIP": "tip",    # Treasury Inflation-Protected Securities ETF
    "GLD": "gld",    # Gold ETF
    "^VIX": "vix",   # CBOE Volatility Index
}


def main() -> None:
    """Build and export the master macroeconomic and multi-asset dataset."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Required input file '{INPUT_CSV.name}' not found in {SCRIPT_DIR}. "
            "Run '01_collapse_kalshi_distributions.py' first."
        )

    print("=" * 75)
    print(" STEP 2: BUILDING MASTER MACROECONOMIC & MULTI-ASSET DATASET")
    print("=" * 75)

    df = pd.read_csv(INPUT_CSV)

    # 1. Map official BLS prints, consensus medians, release dates, and status flags
    df["actual_cpi"] = df["event"].map(
        lambda x: VERIFIED_MACRO_DATA.get(x, (np.nan,) * 4)[0]
    )
    df["consensus_cpi"] = df["event"].map(
        lambda x: VERIFIED_MACRO_DATA.get(x, (np.nan,) * 4)[1]
    )
    df["release_date"] = df["event"].map(
        lambda x: VERIFIED_MACRO_DATA.get(x, (np.nan,) * 4)[2]
    )
    df["release_status"] = df["event"].map(
        lambda x: VERIFIED_MACRO_DATA.get(x, (np.nan,) * 4)[3]
    )

    # Sample-selection indicators:
    # is_valid_bls_release == 1 for all 57 official BLS releases (excludes CPI-25OCT)
    # is_clean_schedule == 1 for all 55 un-delayed standard 1-month releases
    df["is_valid_bls_release"] = np.where(
        df["release_status"] != "Cancelled_Shutdown", 1, 0
    )
    df["is_clean_schedule"] = np.where(df["release_status"] == "Normal", 1, 0)

    # 2. Assign chronological market maturity regimes
    rel_dt = pd.to_datetime(df["release_date"])
    df["regime_2split"] = np.where(
        rel_dt < pd.to_datetime("2024-01-01"),
        "Early (2021-2023)",
        "Mature (2024-2026)",
    )

    conditions = [
        rel_dt < pd.to_datetime("2023-01-01"),
        (rel_dt >= pd.to_datetime("2023-01-01"))
        & (rel_dt < pd.to_datetime("2025-05-01")),
        rel_dt >= pd.to_datetime("2025-05-01"),
    ]
    choices = [
        "Regime 1: Inflation Surge (2021-2022)",
        "Regime 2: Disinflation Consolidation (2023-Apr 2025)",
        "Regime 3: Post-CFTC Institutional Boom (May 2025-2026)",
    ]
    df["regime_3split"] = np.select(conditions, choices, default="Other")

    # 3. Compute forecast errors, surprises, and pre-release crowd divergence
    # Forecast Error = Forecast - Actual (negative values indicate underprediction)
    df["kalshi_error"] = round(df["kalshi_expected_cpi"] - df["actual_cpi"], 4)
    df["consensus_error"] = round(df["consensus_cpi"] - df["actual_cpi"], 4)

    df["kalshi_abs_error"] = df["kalshi_error"].abs().round(4)
    df["consensus_abs_error"] = df["consensus_error"].abs().round(4)

    # Relative Absolute Error < 0 indicates a smaller absolute error for Kalshi
    df["relative_abs_error"] = round(
        df["kalshi_abs_error"] - df["consensus_abs_error"], 4
    )
    df["kalshi_beats_consensus"] = np.where(
        df["kalshi_abs_error"] < df["consensus_abs_error"], 1, 0
    )

    # Inflation Surprise = Actual - Forecast (positive = hotter than expected)
    df["kalshi_surprise"] = round(df["actual_cpi"] - df["kalshi_expected_cpi"], 4)
    df["consensus_surprise"] = round(df["actual_cpi"] - df["consensus_cpi"], 4)

    # Pre-Release Crowd Divergence = Kalshi Expected - Consensus Median
    # Identity: consensus_surprise - kalshi_surprise == crowd_divergence
    df["crowd_divergence"] = round(
        df["kalshi_expected_cpi"] - df["consensus_cpi"], 4
    )

    # Standardized surprise scaled by pre-release implied CPI standard deviation
    df["kalshi_surprise_z"] = round(
        df["kalshi_surprise"] / df["kalshi_std_cpi"].clip(lower=0.03), 4
    )

    # 4. Download daily Open and Close prices via yfinance
    min_date = (rel_dt.min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    max_date = (rel_dt.max() + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    tickers_list = list(ASSET_MAP.keys())

    print(
        f"Downloading Open & Close prices for {len(tickers_list)} benchmarks"
        f" ({min_date} to {max_date})..."
    )
    raw_mkt = yf.download(
        tickers_list,
        start=min_date,
        end=max_date,
        auto_adjust=True,
        progress=False,
    )

    close_df = raw_mkt["Close"].copy()
    open_df = raw_mkt["Open"].copy()
    close_df.index = pd.to_datetime(close_df.index).tz_localize(None)
    open_df.index = pd.to_datetime(open_df.index).tz_localize(None)

    for prefix in ASSET_MAP.values():
        df[f"{prefix}_overnight_ret_pct"] = np.nan  # Close_{t-1} -> Open_t (%)
        df[f"{prefix}_intraday_ret_pct"] = np.nan   # Open_t      -> Close_t (%)
        df[f"{prefix}_daily_ret_pct"] = np.nan      # Close_{t-1} -> Close_t (%)

    df["vix_level_prev_close"] = np.nan
    df["vix_level_open_chg"] = np.nan   # VIX level change at 9:30 AM ET open (pts)
    df["vix_level_daily_chg"] = np.nan  # VIX level change at 4:00 PM ET close (pts)

    for idx, row in df.iterrows():
        dt = pd.to_datetime(row["release_date"])
        sub_close = close_df.loc[:dt]
        sub_open = open_df.loc[:dt]

        if len(sub_close) >= 2 and sub_close.index[-1] == dt:
            for ticker, prefix in ASSET_MAP.items():
                if ticker not in sub_close.columns:
                    continue
                c_prev = sub_close[ticker].iloc[-2]
                o_curr = sub_open[ticker].iloc[-1]
                c_curr = sub_close[ticker].iloc[-1]

                if pd.notna(c_prev) and c_prev > 0 and pd.notna(c_curr):
                    daily_ret = ((c_curr / c_prev) - 1.0) * 100.0
                    df.loc[idx, f"{prefix}_daily_ret_pct"] = round(
                        float(daily_ret), 4
                    )

                    if pd.notna(o_curr) and o_curr > 0:
                        overnight_ret = ((o_curr / c_prev) - 1.0) * 100.0
                        intraday_ret = ((c_curr / o_curr) - 1.0) * 100.0
                        df.loc[idx, f"{prefix}_overnight_ret_pct"] = round(
                            float(overnight_ret), 4
                        )
                        df.loc[idx, f"{prefix}_intraday_ret_pct"] = round(
                            float(intraday_ret), 4
                        )

                    if ticker == "^VIX":
                        df.loc[idx, "vix_level_prev_close"] = round(float(c_prev), 2)
                        df.loc[idx, "vix_level_daily_chg"] = round(
                            float(c_curr - c_prev), 2
                        )
                        if pd.notna(o_curr):
                            df.loc[idx, "vix_level_open_chg"] = round(
                                float(o_curr - c_prev), 2
                            )

    # 5. Construct 60/40 equity-bond benchmark returns (60% SPY + 40% TLT)
    df["port_60_40_overnight_ret_pct"] = round(
        0.60 * df["spy_overnight_ret_pct"] + 0.40 * df["tlt_overnight_ret_pct"], 4
    )
    df["port_60_40_daily_ret_pct"] = round(
        0.60 * df["spy_daily_ret_pct"] + 0.40 * df["tlt_daily_ret_pct"], 4
    )

    df = df.sort_values(by="release_date").reset_index(drop=True)
    df.to_csv(OUTPUT_CSV, index=False)

    # 6. Summary Verification
    valid_df = df[df["is_valid_bls_release"] == 1]
    regime_3 = valid_df[
        valid_df["regime_3split"]
        == "Regime 3: Post-CFTC Institutional Boom (May 2025-2026)"
    ]

    print(
        f"--> Saved Master Research Dataset ({len(df)} rows,"
        f" {len(df.columns)} columns) to:"
    )
    print(f"    '{OUTPUT_CSV.name}'\n")
    print(f"Accuracy Summary (Valid Official BLS Releases, N = {len(valid_df)}):")
    print(
        "  Full Sample (2021-2026):       Kalshi MAE ="
        f" {valid_df['kalshi_abs_error'].mean():.4f}% | Consensus MAE ="
        f" {valid_df['consensus_abs_error'].mean():.4f}%"
    )
    print(
        "  Full Sample Bias (Mean Err):   Kalshi Bias ="
        f" {valid_df['kalshi_error'].mean():+.4f}% | Consensus Bias ="
        f" {valid_df['consensus_error'].mean():+.4f}%"
    )
    print(
        "  Regime 3 (May 2025-Aug 2026):  Kalshi MAE ="
        f" {regime_3['kalshi_abs_error'].mean():.4f}% | Consensus MAE ="
        f" {regime_3['consensus_abs_error'].mean():.4f}%"
    )
    print("=" * 75)
    print("Step 2 Complete: Master macroeconomic and multi-asset dataset exported.")


if __name__ == "__main__":
    main()