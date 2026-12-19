"""Step 1: Kalshi CPI Contract Calibration and Implied Distribution Extraction.

Thesis:
    Forecasting US Inflation with Prediction Markets: Evidence from Kalshi
Author:
    Ian Monin, MSc in Finance, HEC Lausanne (University of Lausanne)

Description:
    1. Cleans and audits all settled Kalshi headline month-over-month (MoM) CPI
       binary contracts (N = 493 raw contracts; N = 461 actively traded contracts
       across 62 monthly event tickers).
    2. Computes contract-level calibration metrics (Brier score, clipped
       logarithmic loss, probability decile assignments, and bid-ask spreads).
    3. Recovers monotonic discrete implied CPI probability mass functions (PMFs)
       aligned with the 0.1% Bureau of Labor Statistics (BLS) reporting grid for
       all multi-strike monthly ladders (N = 58), extracting expected CPI,
       median, mode, implied standard deviation, interquartile range, skewness,
       kurtosis, Shannon entropy, and out-of-the-money upside contract details.

Input:
    kalshi_KXCPI_settled_markets.csv

Outputs:
    - 01_kalshi_contract_level_calibration.csv
    - 01_kalshi_monthly_distributions.csv
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_CSV = SCRIPT_DIR / "kalshi_KXCPI_settled_markets.csv"
OUT_MONTHLY_CSV = SCRIPT_DIR / "01_kalshi_monthly_distributions.csv"
OUT_CONTRACT_CSV = SCRIPT_DIR / "01_kalshi_contract_level_calibration.csv"


def parse_strike(ticker: str) -> float:
    """Extract the numerical strike threshold k (%) from a Kalshi market ticker.

    Kalshi CPI tickers encode the threshold after '-T' (using 'N' or '-' for
    negative thresholds, e.g., 'T0.2', 'T-0.1', 'TN0.3'). Each binary contract
    pays $1 if realized headline MoM CPI strictly exceeds k% (CPI > k).
    """
    match = re.search(r"-T(-?N?\d+\.?\d*)", str(ticker))
    if match:
        val = match.group(1).replace("N", "-")
        return round(float(val), 4)
    return np.nan


def enforce_monotonic_survival(probs: np.ndarray) -> np.ndarray:
    """Enforce a non-increasing survival curve S(k) = P(CPI > k) across strikes.

    Resolves minor bid-ask bounce or asynchronous last-trade inversions across
    adjacent strikes via iterative adjacent-pair averaging and clips outputs
    to [0.0, 1.0].
    """
    p = np.array(probs, dtype=float).copy()
    n = len(p)
    for _ in range(n):
        violated = False
        for i in range(n - 1):
            if p[i] < p[i + 1]:
                avg = 0.5 * (p[i] + p[i + 1])
                p[i] = avg
                p[i + 1] = avg
                violated = True
        if not violated:
            break
    return np.clip(p, 0.0, 1.0)


def interpolate_cdf_quantile(
    outcomes: np.ndarray, weights: np.ndarray, q: float
) -> float:
    """Compute the q-th quantile via linear interpolation of a discrete CDF."""
    cum_w = np.cumsum(weights)
    idx = np.searchsorted(cum_w, q)
    if idx == 0:
        return float(outcomes[0])
    if idx >= len(outcomes):
        return float(outcomes[-1])
    w_prev = cum_w[idx - 1]
    w_curr = cum_w[idx]
    if w_curr == w_prev:
        return float(outcomes[idx])
    frac = (q - w_prev) / (w_curr - w_prev)
    return float(outcomes[idx - 1] + frac * (outcomes[idx] - outcomes[idx - 1]))


def main() -> None:
    """Run contract-level calibration export and monthly PMF extraction."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Required input file '{INPUT_CSV.name}' not found in {SCRIPT_DIR}."
        )

    print("=" * 75)
    print(" STEP 1: KALSHI CONTRACT CALIBRATION & IMPLIED DISTRIBUTION EXTRACTION")
    print("=" * 75)

    raw_df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(raw_df)} settled contract rows from '{INPUT_CSV.name}'.")

    # Standardize strike thresholds, event identifiers, and numeric price fields
    raw_df["strike"] = raw_df["market_ticker"].apply(parse_strike)
    raw_df["clean_event"] = (
        raw_df["event_ticker"].str.replace("KXCPI-", "CPI-").str.strip()
    )
    raw_df["volume_clean"] = pd.to_numeric(
        raw_df["volume"], errors="coerce"
    ).fillna(0.0)
    raw_df["last_price_clean"] = pd.to_numeric(
        raw_df["last_price_dollars"], errors="coerce"
    )
    raw_df["yes_bid_clean"] = pd.to_numeric(
        raw_df["yes_bid_dollars"], errors="coerce"
    )
    raw_df["yes_ask_clean"] = pd.to_numeric(
        raw_df["yes_ask_dollars"], errors="coerce"
    )

    # Binary settlement payoff: 1.0 for 'yes', 0.0 for 'no'
    raw_df["outcome_binary"] = np.where(
        raw_df["result"].str.lower() == "yes", 1.0, 0.0
    )

    # Contract-level proper scoring rules: Brier score and clipped log-loss
    raw_df["brier_score"] = (
        raw_df["last_price_clean"] - raw_df["outcome_binary"]
    ) ** 2
    p_clip = np.clip(raw_df["last_price_clean"], 0.005, 0.995)
    y_bin = raw_df["outcome_binary"]
    raw_df["log_loss"] = -(
        y_bin * np.log(p_clip) + (1.0 - y_bin) * np.log(1.0 - p_clip)
    )

    # Valid bid-ask spread when both quotes are populated and non-crossed
    valid_ba = (
        raw_df["yes_bid_clean"].notna()
        & raw_df["yes_ask_clean"].notna()
        & (raw_df["yes_ask_clean"] >= raw_df["yes_bid_clean"])
        & (raw_df["yes_ask_clean"] - raw_df["yes_bid_clean"] <= 0.50)
    )
    raw_df["bid_ask_spread"] = np.where(
        valid_ba, raw_df["yes_ask_clean"] - raw_df["yes_bid_clean"], np.nan
    )

    # Active-contract indicator: positive trading volume and valid trade price
    raw_df["is_traded"] = (raw_df["volume_clean"] > 0) & (
        raw_df["last_price_clean"].notna()
    )

    # -------------------------------------------------------------------------
    # PART A: CONTRACT-LEVEL CALIBRATION DATASET (N = 461 Traded Contracts)
    # -------------------------------------------------------------------------
    traded_contracts = raw_df[
        raw_df["is_traded"] & raw_df["strike"].notna()
    ].copy()
    traded_contracts["release_date"] = traded_contracts["close_time"].str.slice(
        0, 10
    )

    # Align delayed September 2025 CPI release date (autumn 2025 federal shutdown)
    traded_contracts.loc[
        traded_contracts["clean_event"] == "CPI-25SEP", "release_date"
    ] = "2025-10-24"

    # Assign implied probability deciles for reliability-curve diagnostics
    bins = np.linspace(0.0, 1.0, 11)
    labels = [f"{int(bins[i] * 100)}-{int(bins[i + 1] * 100)}%" for i in range(10)]
    traded_contracts["prob_decile"] = pd.cut(
        traded_contracts["last_price_clean"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    contract_export_cols = [
        "market_ticker",
        "clean_event",
        "release_date",
        "close_time",
        "strike",
        "last_price_clean",
        "yes_bid_clean",
        "yes_ask_clean",
        "bid_ask_spread",
        "volume_clean",
        "result",
        "outcome_binary",
        "brier_score",
        "log_loss",
        "prob_decile",
    ]
    traded_contracts = traded_contracts.sort_values(
        by=["release_date", "strike"]
    ).reset_index(drop=True)
    traded_contracts[contract_export_cols].to_csv(OUT_CONTRACT_CSV, index=False)

    print(
        f"--> Saved {len(traded_contracts)} traded individual contracts to:"
        f" '{OUT_CONTRACT_CSV.name}'"
    )
    print(
        "    Overall Contract-Level Brier Score:"
        f" {traded_contracts['brier_score'].mean():.4f}"
    )

    # -------------------------------------------------------------------------
    # PART B: MONTHLY DISCRETE PMF EXTRACTION (N = 58 Multi-Strike Ladders)
    # -------------------------------------------------------------------------
    monthly_records = []

    for event, group in raw_df.groupby("clean_event"):
        g_traded = (
            group[group["is_traded"] & group["strike"].notna()]
            .sort_values(by="strike")
            .copy()
        )

        # Require at least three traded strikes to construct a monthly distribution
        if len(g_traded) < 3:
            continue

        strikes = g_traded["strike"].values
        raw_surv = g_traded["last_price_clean"].values

        # Enforce non-increasing survival curve S(k) = P(CPI > k)
        surv = enforce_monotonic_survival(raw_surv)

        outcomes = []
        probs = []

        # 1. Lower tail: CPI <= k_1 assigned to discrete boundary outcome k_1
        p_low = max(0.0, 1.0 - surv[0])
        outcomes.append(strikes[0])
        probs.append(p_low)

        # 2. Interior intervals: k_i < CPI <= k_{i+1}.
        # On the discrete 0.1% BLS grid, valid prints inside (k_i, k_{i+1}] are
        # {k_i + 0.1, ..., k_{i+1}}, centered at ((k_i + 0.1) + k_{i+1}) / 2.0.
        # For standard 0.1% strike spacing, this reduces exactly to k_{i+1}.
        for i in range(len(strikes) - 1):
            p_bin = max(0.0, surv[i] - surv[i + 1])
            center_outcome = ((strikes[i] + 0.1) + strikes[i + 1]) / 2.0
            outcomes.append(round(center_outcome, 4))
            probs.append(p_bin)

        # 3. Upper tail: CPI > k_max assigned to discrete outcome k_max + 0.1
        p_high = max(0.0, surv[-1])
        outcomes.append(round(strikes[-1] + 0.1, 4))
        probs.append(p_high)

        outcomes = np.array(outcomes, dtype=float)
        probs = np.array(probs, dtype=float)

        total_p = probs.sum()
        if total_p <= 0:
            continue
        weights = probs / total_p

        # --- Moments of the Kalshi Implied CPI Distribution ---
        mean_cpi = float(np.sum(weights * outcomes))

        q25 = interpolate_cdf_quantile(outcomes, weights, 0.25)
        median_cpi = interpolate_cdf_quantile(outcomes, weights, 0.50)
        q75 = interpolate_cdf_quantile(outcomes, weights, 0.75)
        iqr_cpi = q75 - q25

        mode_cpi = float(outcomes[np.argmax(weights)])
        max_bin_prob = float(np.max(weights))

        variance = float(np.sum(weights * ((outcomes - mean_cpi) ** 2)))
        std_cpi = float(np.sqrt(max(variance, 1e-8)))

        if std_cpi > 0.02:
            third_moment = float(np.sum(weights * ((outcomes - mean_cpi) ** 3)))
            skew_cpi = float(third_moment / (std_cpi**3))
            fourth_moment = float(np.sum(weights * ((outcomes - mean_cpi) ** 4)))
            kurt_cpi = float(fourth_moment / (std_cpi**4))
        else:
            skew_cpi = 0.0
            kurt_cpi = 3.0

        # Shannon entropy in nats: H = -sum(p * ln(p)) over positive-mass bins
        pos_w = weights[weights > 1e-6]
        entropy = float(-np.sum(pos_w * np.log(pos_w)))

        # Microstructure and liquidity metrics
        total_vol = float(group["volume_clean"].sum())
        n_total_strikes = len(group)
        n_traded_strikes = len(g_traded)
        mean_spread = float(g_traded["bid_ask_spread"].mean())

        # At-the-money (ATM) strike: threshold with survival price closest to 0.50
        atm_idx = int(np.argmin(np.abs(surv - 0.50)))
        atm_strike = float(strikes[atm_idx])
        atm_prob = float(surv[atm_idx])
        atm_spread = float(g_traded["bid_ask_spread"].iloc[atm_idx])

        # Out-of-the-money upside CPI contract (Appendix III.1 overlay diagnostic):
        # select the traded strike closest to p = 0.25 within [0.12, 0.45].
        otm_candidates = g_traded[
            (g_traded["last_price_clean"] >= 0.12)
            & (g_traded["last_price_clean"] <= 0.45)
        ]
        if len(otm_candidates) > 0:
            best_otm_idx = (
                (otm_candidates["last_price_clean"] - 0.25).abs().idxmin()
            )
            otm_row = otm_candidates.loc[best_otm_idx]
        else:
            above_mean = g_traded[g_traded["strike"] >= round(mean_cpi, 1)]
            otm_row = (
                above_mean.iloc[0] if len(above_mean) > 0 else g_traded.iloc[-1]
            )

        otm_strike = float(otm_row["strike"])
        otm_price = float(otm_row["last_price_clean"])
        otm_won = int(otm_row["outcome_binary"])

        event_brier = float(g_traded["brier_score"].mean())

        close_time_str = str(g_traded["close_time"].iloc[0])
        kalshi_close_date = close_time_str[:10]

        monthly_records.append(
            {
                "event": event,
                "kalshi_close_date": kalshi_close_date,
                "close_time_utc": close_time_str,
                "kalshi_expected_cpi": round(mean_cpi, 4),
                "kalshi_median_cpi": round(median_cpi, 4),
                "kalshi_mode_cpi": round(mode_cpi, 2),
                "kalshi_std_cpi": round(std_cpi, 4),
                "kalshi_iqr_cpi": round(iqr_cpi, 4),
                "kalshi_skew_cpi": round(skew_cpi, 4),
                "kalshi_kurt_cpi": round(kurt_cpi, 4),
                "kalshi_entropy": round(entropy, 4),
                "kalshi_max_bin_prob": round(max_bin_prob, 4),
                "contracts_in_ladder": n_total_strikes,
                "traded_contracts_in_ladder": n_traded_strikes,
                "total_volume": round(total_vol, 2),
                "log_volume": round(np.log(max(total_vol, 1.0)), 4),
                "mean_bid_ask_spread": (
                    round(mean_spread, 4) if not np.isnan(mean_spread) else np.nan
                ),
                "atm_strike": atm_strike,
                "atm_prob": round(atm_prob, 4),
                "atm_bid_ask_spread": (
                    round(atm_spread, 4) if not np.isnan(atm_spread) else np.nan
                ),
                "otm_hedge_strike": otm_strike,
                "otm_hedge_price": round(otm_price, 4),
                "otm_hedge_won": otm_won,
                "event_brier_score": round(event_brier, 4),
            }
        )

    monthly_df = pd.DataFrame(monthly_records)
    monthly_df = monthly_df.sort_values(by="kalshi_close_date").reset_index(
        drop=True
    )
    monthly_df.to_csv(OUT_MONTHLY_CSV, index=False)

    print(
        f"--> Saved {len(monthly_df)} monthly CPI distributions to:"
        f" '{OUT_MONTHLY_CSV.name}'\n"
    )
    print("Preview of Kalshi Monthly Implied Distributions (Last 10 Releases):")
    preview_cols = [
        "event",
        "kalshi_close_date",
        "kalshi_expected_cpi",
        "kalshi_std_cpi",
        "kalshi_skew_cpi",
        "kalshi_entropy",
        "total_volume",
    ]
    print(monthly_df[preview_cols].tail(10).to_string(index=False))
    print("=" * 75)
    print("Step 1 Complete: Implied distributions and calibration dataset exported.")


if __name__ == "__main__":
    main()