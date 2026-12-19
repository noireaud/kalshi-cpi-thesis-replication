"""Step 3: Econometric Analysis, Robustness Checks, and Reproducibility Log.

Thesis:
    Forecasting US Inflation with Prediction Markets: Evidence from Kalshi
Author:
    Ian Monin, MSc in Finance, HEC Lausanne (University of Lausanne)

Description:
    Reproduces all empirical tables and statistical tests reported in Chapters 3
    and 4 and Appendices I through III:
      - Table 3.1 & Appendix I (Table I.1): Descriptive statistics (N = 57).
      - Table 4.1: Contract-level probabilistic calibration, Brier Skill Score,
        and Mincer-Zarnowitz regressions with White HC3 and monthly
        event-clustered standard errors (N = 461; N = 451 check).
      - Table 4.2, Appendix I (Table I.2), & Appendix II (Table II.1): Point
        forecast accuracy comparison, Harvey-Leybourne-Newbold adjusted
        Diebold-Mariano tests, 0.1% BLS grid alignment, schedule robustness
        (N = 55), and monthly Mincer-Zarnowitz regressions.
      - Table 4.3 & Appendix II (Table II.2): Accuracy across chronological
        market maturity regimes and continuous liquidity/strike-breadth OLS.
      - Table 4.4 & Appendix II (Table II.3): Collinearity diagnostics,
        Fair-Shiller (1990) forecast encompassing regressions across maturity
        regimes, and plain bivariate joint asset-return OLS.
      - Table 4.5: Cross-asset event-study regressions across Overnight
        Announcement Gap (9:30 AM ET) and Full-Day (4:00 PM ET) return windows.
      - Table 4.6: Pre-release implied uncertainty (sigma_Kalshi) and VIX
        announcement-day volatility reactions.
      - Appendix III (Tables III.1-III.2): Exploratory 100% 60/40 CPI-day
        binary overlay diagnostic and software environment metadata.

Inputs:
    - 02_master_thesis_dataset.csv
    - 01_kalshi_contract_level_calibration.csv

Outputs:
    - 03_thesis_tables_output.txt
    - Updates 02_master_thesis_dataset.csv with 0.1% grid-rounded forecast and
      exploratory overlay return columns.
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import statsmodels
import statsmodels.api as sm

SCRIPT_DIR = Path(__file__).resolve().parent
MASTER_CSV = SCRIPT_DIR / "02_master_thesis_dataset.csv"
CONTRACT_CSV = SCRIPT_DIR / "01_kalshi_contract_level_calibration.csv"
OUTPUT_TXT = SCRIPT_DIR / "03_thesis_tables_output.txt"


class DualLogger:
    """Mirror stdout simultaneously to the terminal and a UTF-8 log file."""

    def __init__(self, filepath: Path):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")

    def write(self, message: str) -> None:
        self.terminal.write(message)
        self.log.write(message)

    def flush(self, *args, **kwargs) -> None:
        self.terminal.flush()
        self.log.flush()

    def close(self) -> None:
        self.log.close()


def stars(pval: float) -> str:
    """Return conventional statistical significance markers (*, **, ***)."""
    if pd.isna(pval):
        return ""
    if pval < 0.01:
        return "***"
    if pval < 0.05:
        return "**"
    if pval < 0.10:
        return "*"
    return ""


def round_bls_grid(series: pd.Series) -> pd.Series:
    """Round continuous CPI expectations to the 0.1% BLS grid (half-up)."""
    return series.apply(
        lambda x: float(
            Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        )
        if pd.notna(x)
        else np.nan
    )


def diebold_mariano_test(
    e1: np.ndarray, e2: np.ndarray, power: int = 1
) -> tuple[float, float]:
    """Diebold-Mariano (1995) test with Harvey-Leybourne-Newbold (1997) correction.

    Evaluates d_t = |e1_t|^power - |e2_t|^power for non-overlapping one-step
    forecasts (h = 1). Negative statistics favor Forecast 1.
    """
    d = (np.abs(e1) ** power) - (np.abs(e2) ** power)
    n = len(d)
    if n < 2:
        return 0.0, 1.0
    d_bar = np.mean(d)
    gamma_0 = np.var(d, ddof=1)
    if gamma_0 <= 1e-12:
        return 0.0, 1.0
    dm_stat = d_bar / np.sqrt(gamma_0 / n)
    hln_stat = dm_stat * np.sqrt((n - 1.0) / n)
    p_val = 2.0 * stats.t.sf(np.abs(hln_stat), df=n - 1)
    return float(hln_stat), float(p_val)


def fit_ols_hc3(y: pd.Series, X: pd.DataFrame):
    """Estimate OLS with White's HC3 heteroskedasticity-robust standard errors."""
    data = pd.concat([y, X], axis=1).dropna()
    y_clean = data.iloc[:, 0]
    X_clean = sm.add_constant(data.iloc[:, 1:])
    return sm.OLS(y_clean, X_clean).fit(cov_type="HC3")


def fit_ols_clustered(y: pd.Series, X: pd.DataFrame, groups: pd.Series):
    """Estimate OLS with standard errors clustered by group identifier."""
    data = pd.concat([y, X, groups.rename("_cluster_id")], axis=1).dropna()
    y_clean = data.iloc[:, 0]
    X_clean = sm.add_constant(data.iloc[:, 1:-1])
    g_clean = data["_cluster_id"]
    return sm.OLS(y_clean, X_clean).fit(
        cov_type="cluster", cov_kwds={"groups": g_clean}
    )


def main() -> None:
    """Execute the full econometric pipeline and export formatted tables."""
    if not MASTER_CSV.exists() or not CONTRACT_CSV.exists():
        raise FileNotFoundError(
            "Required CSV inputs not found. Run Scripts 01 and 02 before Script 03."
        )

    logger = DualLogger(OUTPUT_TXT)
    original_stdout = sys.stdout
    sys.stdout = logger

    try:
        df_all = pd.read_csv(MASTER_CSV)
        contracts = pd.read_csv(CONTRACT_CSV)

        # Align continuous Kalshi expectations to the discrete 0.1% BLS grid
        df_all["kalshi_rounded_cpi"] = round_bls_grid(
            df_all["kalshi_expected_cpi"]
        )
        df_all["kalshi_rounded_abs_error"] = (
            (df_all["kalshi_rounded_cpi"] - df_all["actual_cpi"]).abs().round(4)
        )

        # Primary analytical sample: N = 57 official BLS CPI releases
        # (excludes October 2025 CPI cancelled during the 43-day federal shutdown)
        df = (
            df_all[df_all["is_valid_bls_release"] == 1]
            .copy()
            .reset_index(drop=True)
        )
        df_clean55 = (
            df_all[df_all["is_clean_schedule"] == 1].copy().reset_index(drop=True)
        )

        valid_events = set(df["event"].unique())
        contracts_valid57 = (
            contracts[contracts["clean_event"].isin(valid_events)]
            .copy()
            .reset_index(drop=True)
        )

        print("=" * 92)
        print(" HEC LAUSANNE MScF THESIS — ECONOMETRIC & REPRODUCIBILITY OUTPUT")
        print("=" * 92)
        print(
            f"Total Kalshi CPI Monthly Ladders:          N = {len(df_all):>3}"
            " (Nov 2021 - Aug 2026)"
        )
        print(
            f"Valid Official BLS Releases (Main Sample): N = {len(df):>3}"
            " (Excludes Cancelled Oct 2025)"
        )
        print(
            f"Un-delayed Standard 1-Month Schedule:      N = {len(df_clean55):>3}"
            " (Appendix Check)"
        )
        print(
            f"Total Traded Binary Contracts (All):       N = {len(contracts):>3}"
            " (Across 62 Event Tickers)"
        )
        print(
            f"Traded Contracts in 57 Official Releases:  N = {len(contracts_valid57):>3}"
            " (Excludes 2021 Tests & Oct 25)\n"
        )

        # =====================================================================
        # TABLE 3.1: DESCRIPTIVE STATISTICS (MAIN SAMPLE, N = 57)
        # =====================================================================
        print("=" * 92)
        print(
            "TABLE 3.1: DESCRIPTIVE STATISTICS OF MACRO, KALSHI & ASSET"
            " VARIABLES (N = 57)"
        )
        print("=" * 92)
        main_desc_vars = [
            ("actual_cpi", "Actual Headline CPI MoM (%)"),
            ("kalshi_expected_cpi", "Kalshi Expected CPI MoM (mu_Kalshi, %)"),
            ("consensus_cpi", "Consensus Expected CPI MoM (%)"),
            ("kalshi_error", "Kalshi Forecast Error (K - Actual, %)"),
            ("consensus_error", "Consensus Forecast Error (C - Actual, %)"),
            ("crowd_divergence", "Pre-Release Crowd Divergence (K - C, %)"),
            ("kalshi_std_cpi", "Kalshi Implied CPI Std Dev (sigma_K, %)"),
            ("total_volume", "Monthly Contract Volume (Contracts)"),
            ("traded_contracts_in_ladder", "Traded Strikes in Ladder (Count)"),
            ("spy_overnight_ret_pct", "S&P 500 (SPY) Overnight Gap Return (%)"),
            ("spy_daily_ret_pct", "S&P 500 (SPY) Full-Day Return (%)"),
            ("qqq_overnight_ret_pct", "Nasdaq 100 (QQQ) Overnight Gap Return (%)"),
            ("qqq_daily_ret_pct", "Nasdaq 100 (QQQ) Full-Day Return (%)"),
            ("iwm_daily_ret_pct", "Russell 2000 (IWM) Full-Day Return (%)"),
            ("xlre_daily_ret_pct", "Real Estate (XLRE) Full-Day Return (%)"),
            ("tlt_overnight_ret_pct", "20+Y Treasury (TLT) Overnight Return (%)"),
            ("tlt_daily_ret_pct", "20+Y Treasury (TLT) Full-Day Return (%)"),
            ("ief_daily_ret_pct", "7-10Y Treasury (IEF) Full-Day Return (%)"),
            ("shy_daily_ret_pct", "1-3Y Treasury (SHY) Full-Day Return (%)"),
            ("tip_daily_ret_pct", "TIPS (TIP) Full-Day Return (%)"),
            ("gld_daily_ret_pct", "Gold (GLD) Full-Day Return (%)"),
            ("vix_level_daily_chg", "VIX Daily Change (Volatility Points)"),
            (
                "port_60_40_overnight_ret_pct",
                "60/40 Portfolio Overnight Gap Return (%)",
            ),
            ("port_60_40_daily_ret_pct", "60/40 Portfolio Full-Day Return (%)"),
        ]
        appendix_desc_vars = [
            ("kalshi_median_cpi", "Kalshi Implied Median CPI MoM (%)"),
            ("kalshi_iqr_cpi", "Kalshi Implied CPI IQR (%)"),
            ("kalshi_skew_cpi", "Kalshi Implied Skewness"),
            ("kalshi_entropy", "Kalshi Shannon Entropy (nats)"),
        ]

        header_desc = (
            f"{'Variable':<42} {'N':>3} {'Mean':>9} {'Std':>9} {'Median':>9}"
            f" {'Min':>9} {'Max':>9}"
        )
        print("Panel A: Main-Text Macro, Prediction Market & Multi-Asset Variables")
        print("-" * 92)
        print(header_desc)
        print("-" * 92)
        for col, label in main_desc_vars:
            s = df[col].dropna()
            if col == "total_volume":
                print(
                    f"{label:<42} {len(s):>3} {s.mean():>9.0f} {s.std():>9.0f}"
                    f" {s.median():>9.0f} {s.min():>9.0f} {s.max():>9.0f}"
                )
            else:
                print(
                    f"{label:<42} {len(s):>3} {s.mean():>9.4f} {s.std():>9.4f}"
                    f" {s.median():>9.4f} {s.min():>9.4f} {s.max():>9.4f}"
                )

        print("-" * 92)
        print("Panel B: Appendix Distributional Variables")
        print("-" * 92)
        for col, label in appendix_desc_vars:
            s = df[col].dropna()
            print(
                f"{label:<42} {len(s):>3} {s.mean():>9.4f} {s.std():>9.4f}"
                f" {s.median():>9.4f} {s.min():>9.4f} {s.max():>9.4f}"
            )
        print(
            "Note: Settled-market API yes_bid/yes_ask fields are omitted because"
            " Kalshi's settled-markets endpoint does not populate bid quotes after"
            f" April 2025 (available in only {df['atm_bid_ask_spread'].notna().sum()}"
            "/57 releases).\n"
        )

        # =====================================================================
        # TABLE 4.1: CONTRACT-LEVEL PROBABILISTIC CALIBRATION (HYPOTHESIS 1)
        # =====================================================================
        print("=" * 92)
        print(
            "TABLE 4.1: CONTRACT-LEVEL PROBABILISTIC CALIBRATION"
            f" (N = {len(contracts)} TRADED CONTRACTS)"
        )
        print("=" * 92)
        print("Panel A: Reliability / Calibration Curve by Implied Probability Decile")
        print("-" * 92)
        print(
            f"{'Prob Decile':<14} {'N':>5} {'Total Volume':>14} {'Mean Prob':>12}"
            f" {'Actual Hit Rate':>17} {'Diff (P - Y)':>14} {'Brier Score':>12}"
        )
        print("-" * 92)
        for decile, grp in contracts.groupby("prob_decile", observed=False):
            n_c = len(grp)
            vol_c = grp["volume_clean"].sum()
            m_p = grp["last_price_clean"].mean()
            m_y = grp["outcome_binary"].mean()
            diff = m_p - m_y
            bs = grp["brier_score"].mean()
            print(
                f"{str(decile):<14} {n_c:>5} {vol_c:>14,.0f} {m_p:>12.4f}"
                f" {m_y:>17.4f} {diff:>+14.4f} {bs:>12.4f}"
            )

        print("-" * 92)
        print(
            "Panel B: Global Scoring Rules & Mincer-Zarnowitz Calibration"
            " Regressions"
        )
        print("-" * 92)
        for sub_label, c_sub in [
            ("1. All Traded Binary Contracts (Primary, N = 461)", contracts),
            (
                "2. Strictly Within 57 Valid Official BLS Releases (N = 451)",
                contracts_valid57,
            ),
        ]:
            brier = c_sub["brier_score"].mean()
            base_r = c_sub["outcome_binary"].mean()
            ref_b = base_r * (1.0 - base_r)
            bss = 1.0 - (brier / ref_b)
            logloss = c_sub["log_loss"].mean()

            reg_hc3 = fit_ols_hc3(
                c_sub["outcome_binary"], c_sub[["last_price_clean"]]
            )
            reg_clu = fit_ols_clustered(
                c_sub["outcome_binary"],
                c_sub[["last_price_clean"]],
                c_sub["clean_event"],
            )

            a_hat = reg_hc3.params["const"]
            b_hat = reg_hc3.params["last_price_clean"]

            # White HC3 heteroskedasticity-robust inference
            p_a_hc3 = reg_hc3.pvalues["const"]
            t_b1_hc3 = (b_hat - 1.0) / reg_hc3.bse["last_price_clean"]
            p_b1_hc3 = 2.0 * stats.norm.sf(np.abs(t_b1_hc3))
            wald_hc3 = reg_hc3.wald_test(
                "(const = 0), (last_price_clean = 1)", scalar=True
            )

            # Monthly event-clustered inference (shared BLS release shock)
            p_a_clu = reg_clu.pvalues["const"]
            t_b1_clu = (b_hat - 1.0) / reg_clu.bse["last_price_clean"]
            p_b1_clu = 2.0 * stats.norm.sf(np.abs(t_b1_clu))
            wald_clu = reg_clu.wald_test(
                "(const = 0), (last_price_clean = 1)", scalar=True
            )

            print(f"  {sub_label}")
            print(
                f"    Brier Score = {brier:.4f} | Climatology Ref = {ref_b:.4f} |"
                f" Brier Skill Score = {bss * 100:.2f}% | Log-Loss = {logloss:.4f}"
            )
            print(
                f"    OLS Fit (y = alpha + beta * p): alpha = {a_hat:+.4f}, beta ="
                f" {b_hat:+.4f}, R² = {reg_hc3.rsquared * 100:.2f}%"
            )
            print(
                f"    White HC3 Robust SEs:      SE(a) = {reg_hc3.bse['const']:.4f}"
                f" (p = {p_a_hc3:.4f}), SE(b) ="
                f" {reg_hc3.bse['last_price_clean']:.4f}"
                f" (p(b=1) = {p_b1_hc3:.4f}) | Joint Wald Chi2(2) ="
                f" {float(wald_hc3.statistic):.3f} (p = {float(wald_hc3.pvalue):.4f})"
            )
            print(
                f"    Event-Clustered SEs:       SE(a) = {reg_clu.bse['const']:.4f}"
                f" (p = {p_a_clu:.4f}), SE(b) ="
                f" {reg_clu.bse['last_price_clean']:.4f}"
                f" (p(b=1) = {p_b1_clu:.4f}) | Joint Wald Chi2(2) ="
                f" {float(wald_clu.statistic):.3f}"
                f" (p = {float(wald_clu.pvalue):.4f})\n"
            )

        # =====================================================================
        # TABLE 4.2: POINT-FORECAST ACCURACY COMPARISON (HYPOTHESIS 2)
        # =====================================================================
        print("=" * 92)
        print("TABLE 4.2: POINT-FORECAST ACCURACY COMPARISON — KALSHI VS. CONSENSUS")
        print("=" * 92)

        for sample_label, sub in [
            ("Panel A: Primary Sample — All Valid Official BLS Releases (N = 57)", df),
            (
                "Panel B (Appendix I): Un-delayed Normal Schedule Sample (N = 55)",
                df_clean55,
            ),
        ]:
            k_e = sub["kalshi_error"].values
            c_e = sub["consensus_error"].values

            k_bias, c_bias = np.mean(k_e), np.mean(c_e)
            k_mae, c_mae = np.mean(np.abs(k_e)), np.mean(np.abs(c_e))
            k_medae, c_medae = np.median(np.abs(k_e)), np.median(np.abs(c_e))
            k_rmse, c_rmse = np.sqrt(np.mean(k_e**2)), np.sqrt(np.mean(c_e**2))

            wins = int(np.sum(np.abs(k_e) < np.abs(c_e)))
            losses = int(np.sum(np.abs(k_e) > np.abs(c_e)))
            ties = int(np.sum(np.isclose(np.abs(k_e), np.abs(c_e), atol=1e-6)))
            win_rate = (wins / len(sub)) * 100.0

            t_stat, t_pval = stats.ttest_rel(np.abs(k_e), np.abs(c_e))
            _, w_pval = stats.wilcoxon(np.abs(k_e), np.abs(c_e))
            dm_l1, dm_l1_p = diebold_mariano_test(k_e, c_e, power=1)
            dm_l2, dm_l2_p = diebold_mariano_test(k_e, c_e, power=2)

            print(sample_label)
            print("-" * 92)
            print(
                f"{'Metric':<40} {'Kalshi (Crowd)':>18} {'Consensus (Survey)':>20}"
                f" {'Difference':>10}"
            )
            print("-" * 92)
            print(
                f"{'Mean Error (Bias, %)':<40} {k_bias:>+18.4f} {c_bias:>+20.4f}"
                f" {abs(k_bias) - abs(c_bias):>+10.4f}"
            )
            print(
                f"{'Mean Absolute Error (MAE, %)':<40} {k_mae:>18.4f}"
                f" {c_mae:>20.4f} {k_mae - c_mae:>+10.4f}"
            )
            print(
                f"{'Median Absolute Error (MedAE, %)':<40} {k_medae:>18.4f}"
                f" {c_medae:>20.4f} {k_medae - c_medae:>+10.4f}"
            )
            print(
                f"{'Root Mean Squared Error (RMSE, %)':<40} {k_rmse:>18.4f}"
                f" {c_rmse:>20.4f} {k_rmse - c_rmse:>+10.4f}"
            )
            print(
                f"{'Continuous Forecast W-L-T Record':<40}"
                f" {f'{wins}W-{losses}L-{ties}T ({win_rate:.1f}%)':>18}"
                f" {f'{losses}W-{wins}L-{ties}T':>20}"
            )
            print("-" * 92)
            print(
                f"  Diebold-Mariano (L1 / MAE): DM = {dm_l1:+.3f} (p = {dm_l1_p:.4f}) |"
                f" (L2 / MSE): DM = {dm_l2:+.3f} (p = {dm_l2_p:.4f})"
            )
            print(
                f"  Paired t-test on |Error|:   t  = {t_stat:+.3f} (p = {t_pval:.4f}) |"
                f" Wilcoxon p = {w_pval:.4f}\n"
            )

        # Panel C: Discrete 0.1% BLS Reporting Grid Alignment
        print(
            "Panel C: Discrete 0.1% BLS Reporting Grid Alignment"
            " (round(mu_Kalshi, 0.1%) vs. Consensus)"
        )
        print("-" * 92)
        df_post22 = df[
            pd.to_datetime(df["release_date"]) >= pd.to_datetime("2023-01-01")
        ]
        for g_label, g_sub in [
            ("Full Official Sample (2021-2026, N = 57)", df),
            ("Post-2022 Mature Sample (2023-2026, N = 43)", df_post22),
        ]:
            kr_abs = g_sub["kalshi_rounded_abs_error"].values
            c_abs = g_sub["consensus_abs_error"].values
            w_g = int(np.sum(kr_abs < c_abs - 1e-6))
            l_g = int(np.sum(kr_abs > c_abs + 1e-6))
            t_g = int(len(g_sub) - w_g - l_g)
            _, dm_gp = diebold_mariano_test(
                g_sub["kalshi_rounded_cpi"].values - g_sub["actual_cpi"].values,
                g_sub["consensus_error"].values,
                power=1,
            )
            print(
                f"  {g_label:<46} | Rounded Kalshi MAE = {np.mean(kr_abs):.4f}%"
                f" vs. Cons {np.mean(c_abs):.4f}% | Record: {w_g}W - {l_g}L -"
                f" {t_g}T (DM p = {dm_gp:.4f})"
            )
        print("")

        # Panel D (Appendix II): Monthly Mincer-Zarnowitz Point-Forecast Efficiency
        mz_k = fit_ols_hc3(df["actual_cpi"], df[["kalshi_expected_cpi"]])
        mz_c = fit_ols_hc3(df["actual_cpi"], df[["consensus_cpi"]])
        w_k = mz_k.wald_test("(const = 0), (kalshi_expected_cpi = 1)", scalar=True)
        w_c = mz_c.wald_test("(const = 0), (consensus_cpi = 1)", scalar=True)
        print(
            "Panel D (Appendix II): Mincer-Zarnowitz (1969) Point-Forecast"
            " Regressions (Actual_t = alpha + beta * Forecast_t)"
        )
        print("-" * 92)
        print(
            f"  Kalshi Forecast:    alpha = {mz_k.params['const']:+.4f}"
            f" ({mz_k.bse['const']:.4f}), beta ="
            f" {mz_k.params['kalshi_expected_cpi']:.4f}"
            f" ({mz_k.bse['kalshi_expected_cpi']:.4f}), R² = {mz_k.rsquared:.4f},"
            f" Wald Chi2(2) = {float(w_k.statistic):.3f}"
            f" (p = {float(w_k.pvalue):.4f})"
        )
        print(
            f"  Consensus Forecast: alpha = {mz_c.params['const']:+.4f}"
            f" ({mz_c.bse['const']:.4f}), beta ="
            f" {mz_c.params['consensus_cpi']:.4f}"
            f" ({mz_c.bse['consensus_cpi']:.4f}), R² = {mz_c.rsquared:.4f},"
            f" Wald Chi2(2) = {float(w_c.statistic):.3f}"
            f" (p = {float(w_c.pvalue):.4f})\n"
        )

        # =====================================================================
        # TABLE 4.3: MARKET MATURITY REGIMES & LIQUIDITY SCALING (HYPOTHESIS 2)
        # =====================================================================
        print("=" * 92)
        print("TABLE 4.3: STRUCTURAL MATURITY REGIMES & LIQUIDITY SCALING")
        print("=" * 92)
        print("Panel A: Forecast Accuracy Across Chronological & Structural Regimes")
        print("-" * 92)
        print(
            f"{'Regime / Subsample':<43} {'N':>3} {'Avg Vol':>10} {'Strikes':>7}"
            f" {'Kalshi MAE':>11} {'Cons MAE':>9} {'Diff':>8} {'DM p':>7}"
        )
        print("-" * 92)

        subsamples = [
            ("Full Official Sample (Nov 2021 - Aug 2026)", df),
            (
                "Regime 1: Early Retail & Surge (2021-2022)",
                df[df["regime_3split"] == "Regime 1: Inflation Surge (2021-2022)"],
            ),
            ("Post-2022 Mature Sample (2023-Aug 2026)", df_post22),
            (
                "Regime 2: Consolidation (2023 - Apr 2025)",
                df[
                    df["regime_3split"]
                    == "Regime 2: Disinflation Consolidation (2023-Apr 2025)"
                ],
            ),
            (
                "Regime 3: Post-CFTC Growth (May 2025-2026)",
                df[
                    df["regime_3split"]
                    == "Regime 3: Post-CFTC Institutional Boom (May 2025-2026)"
                ],
            ),
            (
                "2-Split: Early Period (2021-2023)",
                df[df["regime_2split"] == "Early (2021-2023)"],
            ),
            (
                "2-Split: Mature Period (2024-2026)",
                df[df["regime_2split"] == "Mature (2024-2026)"],
            ),
            (
                "Spotlight: 2026 Subsample (Jan - Aug 2026)",
                df[
                    pd.to_datetime(df["release_date"])
                    >= pd.to_datetime("2026-01-01")
                ],
            ),
        ]

        for label, sub in subsamples:
            n_s = len(sub)
            vol_s = sub["total_volume"].mean()
            str_s = sub["traded_contracts_in_ladder"].mean()
            k_m = sub["kalshi_abs_error"].mean()
            c_m = sub["consensus_abs_error"].mean()
            diff_m = k_m - c_m
            _, dm_p = diebold_mariano_test(
                sub["kalshi_error"].values, sub["consensus_error"].values, power=1
            )
            print(
                f"{label:<43} {n_s:>3} {vol_s:>10,.0f} {str_s:>7.1f}"
                f" {k_m:>11.4f} {c_m:>9.4f} {diff_m:>+8.4f} {dm_p:>7.4f}"
            )

        df["macro_abs_dev"] = (df["actual_cpi"] - df["actual_cpi"].mean()).abs()
        liq_reg1 = fit_ols_hc3(df["kalshi_abs_error"], df[["log_volume"]])
        liq_reg2 = fit_ols_hc3(
            df["kalshi_abs_error"],
            df[["log_volume", "traded_contracts_in_ladder", "macro_abs_dev"]],
        )
        liq_reg3 = fit_ols_hc3(
            df["relative_abs_error"],
            df[["log_volume", "traded_contracts_in_ladder"]],
        )

        print("-" * 92)
        print(
            "Panel B (Table 4.3B / Appendix II): Continuous Liquidity & Strike"
            " Breadth Regressions"
        )
        print(
            "  1. |Kalshi Error| on ln(Volume):                    beta ="
            f" {liq_reg1.params['log_volume']:+.4f}"
            f" (p = {liq_reg1.pvalues['log_volume']:.4f})"
            f"{stars(liq_reg1.pvalues['log_volume'])},"
            f" R² = {liq_reg1.rsquared:.3f}"
        )
        print(
            "  2. |Kalshi Error| on ln(Vol) + Strikes + MacroVol:  beta_lnVol ="
            f" {liq_reg2.params['log_volume']:+.4f}"
            f" (p = {liq_reg2.pvalues['log_volume']:.4f})"
            f"{stars(liq_reg2.pvalues['log_volume'])},"
            f" beta_MacroVol = {liq_reg2.params['macro_abs_dev']:+.4f}"
            f" (p = {liq_reg2.pvalues['macro_abs_dev']:.4f})"
            f"{stars(liq_reg2.pvalues['macro_abs_dev'])},"
            f" R² = {liq_reg2.rsquared:.3f}"
        )
        print(
            "  3. Relative Error (|K| - |C|) on ln(Vol) + Strikes: beta_lnVol ="
            f" {liq_reg3.params['log_volume']:+.4f}"
            f" (p = {liq_reg3.pvalues['log_volume']:.4f})"
            f"{stars(liq_reg3.pvalues['log_volume'])},"
            f" beta_Strikes = {liq_reg3.params['traded_contracts_in_ladder']:+.4f}"
            f" (p = {liq_reg3.pvalues['traded_contracts_in_ladder']:.4f})"
            f"{stars(liq_reg3.pvalues['traded_contracts_in_ladder'])},"
            f" R² = {liq_reg3.rsquared:.3f}\n"
        )

        # =====================================================================
        # TABLE 4.4: PRE-RELEASE CROWD DIVERGENCE & ENCOMPASSING (HYPOTHESIS 3)
        # =====================================================================
        print("=" * 92)
        print(
            "TABLE 4.4: PRE-RELEASE CROWD DIVERGENCE & FAIR-SHILLER (1990)"
            " ENCOMPASSING"
        )
        print("=" * 92)

        corr_sc = df["kalshi_surprise"].corr(df["consensus_surprise"])
        vif_val = 1.0 / (1.0 - corr_sc**2)
        print(
            "Panel A: Multicollinearity Diagnostics Between Kalshi & Consensus"
            " Surprises"
        )
        print(
            f"  Correlation rho(Surprise_Kalshi, Surprise_Consensus) = {corr_sc:.4f}"
            f" | Variance Inflation Factor (VIF) = {vif_val:.2f}\n"
        )

        print(
            "Panel B: Fair-Shiller (1990) Forecast Encompassing Regressions Across"
            " Regimes"
        )
        print(
            "  Model: (Actual_t - Consensus_t) = alpha + gamma * (Kalshi_t -"
            " Consensus_t) + u_t   [White HC3 SEs]"
        )
        print("-" * 92)
        print(
            f"{'Sample / Maturity Regime':<44} {'N':>3} {'Intercept (a)':>14}"
            f" {'Slope (gamma)':>16} {'HC3 SE':>8} {'p-value':>9} {'R² (%)':>8}"
        )
        print("-" * 92)

        enc_regimes = [
            ("Full Sample (Nov 2021 - Aug 2026)", df),
            (
                "Regime 1: Early Retail Launch (2021-2022)",
                df[df["regime_3split"] == "Regime 1: Inflation Surge (2021-2022)"],
            ),
            ("Post-2022 Mature Sample (2023 - Aug 2026)", df_post22),
            (
                "Regime 2: Consolidation (2023 - Apr 2025)",
                df[
                    df["regime_3split"]
                    == "Regime 2: Disinflation Consolidation (2023-Apr 2025)"
                ],
            ),
            (
                "Regime 3: Post-CFTC Growth (May 2025 - 2026)",
                df[
                    df["regime_3split"]
                    == "Regime 3: Post-CFTC Institutional Boom (May 2025-2026)"
                ],
            ),
        ]

        for r_label, r_sub in enc_regimes:
            m_enc = fit_ols_hc3(
                r_sub["consensus_surprise"], r_sub[["crowd_divergence"]]
            )
            a_e = m_enc.params["const"]
            g_e = m_enc.params["crowd_divergence"]
            se_e = m_enc.bse["crowd_divergence"]
            p_e = m_enc.pvalues["crowd_divergence"]
            r2_e = m_enc.rsquared * 100.0
            print(
                f"{r_label:<44} {len(r_sub):>3} {a_e:>+14.4f}"
                f" {g_e:>+13.4f}{stars(p_e):<3} {se_e:>8.4f} {p_e:>9.4f}"
                f" {r2_e:>7.2f}%"
            )
        print("")

        # Panel C (Appendix II): Plain Bivariate Joint OLS
        print(
            "Panel C (Appendix II): Standard Bivariate Joint OLS"
            " (R_t = alpha + beta_K * Surprise_K + beta_C * Surprise_C)"
        )
        print("-" * 92)
        print(
            f"{'Asset Return Window':<30} {'beta_Kalshi':>14} {'p(beta_K)':>10} |"
            f" {'beta_Cons':>14} {'p(beta_C)':>10} {'Joint R²':>10}"
        )
        print("-" * 92)
        for col, label in [
            ("spy_overnight_ret_pct", "SPY Overnight Gap"),
            ("spy_daily_ret_pct", "SPY Full Day"),
            ("qqq_overnight_ret_pct", "QQQ Overnight Gap"),
            ("qqq_daily_ret_pct", "QQQ Full Day"),
            ("tlt_overnight_ret_pct", "TLT Overnight Gap"),
            ("tlt_daily_ret_pct", "TLT Full Day"),
            ("port_60_40_overnight_ret_pct", "60/40 Overnight Gap"),
            ("port_60_40_daily_ret_pct", "60/40 Full Day"),
        ]:
            j_mod = fit_ols_hc3(
                df[col], df[["kalshi_surprise", "consensus_surprise"]]
            )
            bk = j_mod.params["kalshi_surprise"]
            pk = j_mod.pvalues["kalshi_surprise"]
            bc = j_mod.params["consensus_surprise"]
            pc = j_mod.pvalues["consensus_surprise"]
            jr2 = j_mod.rsquared * 100.0
            print(
                f"{label:<30} {bk:>+11.3f}{stars(pk):<3} {pk:>10.4f} |"
                f" {bc:>+11.3f}{stars(pc):<3} {pc:>10.4f} {jr2:>9.2f}%"
            )
        print("")

        # =====================================================================
        # TABLE 4.5: MULTI-ASSET EVENT-STUDY REGRESSIONS (HYPOTHESIS 4A)
        # =====================================================================
        print("=" * 92)
        print(
            "TABLE 4.5: MULTI-ASSET EVENT-STUDY REGRESSIONS (OVERNIGHT GAP VS."
            " FULL-DAY RETURNS)"
        )
        print("White HC3 Heteroskedasticity-Robust p-values; N = 57 Official Releases")
        print("=" * 92)

        asset_specs = [
            ("spy", "S&P 500 (SPY)"),
            ("qqq", "Nasdaq 100 (QQQ)"),
            ("iwm", "Russell 2000 (IWM)"),
            ("xlre", "Real Estate (XLRE)"),
            ("tlt", "20+Y Treasury (TLT)"),
            ("ief", "7-10Y Treasury (IEF)"),
            ("shy", "1-3Y Treasury (SHY)"),
            ("tip", "TIPS (TIP)"),
            ("gld", "Gold (GLD)"),
            ("port_60_40", "60/40 Portfolio"),
        ]

        for window_key, window_title in [
            (
                "overnight_ret_pct",
                "Panel A: Overnight Announcement Gap (Close_{t-1} -> Open_t, 9:30 AM ET)",
            ),
            (
                "daily_ret_pct",
                "Panel B: Full Announcement Day (Close_{t-1} -> Close_t, 4:00 PM ET)",
            ),
        ]:
            print(window_title)
            print("-" * 92)
            print(
                f"{'Asset Class / Ticker':<22} {'Beta_Cons':>11} {'p-val':>8}"
                f" {'R²_Cons':>9} | {'Beta_Kalshi':>12} {'p-val':>8}"
                f" {'R²_Kalshi':>10} {'R² Gain':>9}"
            )
            print("-" * 92)
            for prefix, label in asset_specs:
                col = f"{prefix}_{window_key}"
                m_c = fit_ols_hc3(df[col], df[["consensus_surprise"]])
                m_k = fit_ols_hc3(df[col], df[["kalshi_surprise"]])

                b_c = m_c.params["consensus_surprise"]
                p_c = m_c.pvalues["consensus_surprise"]
                r2_c = m_c.rsquared * 100.0

                b_k = m_k.params["kalshi_surprise"]
                p_k = m_k.pvalues["kalshi_surprise"]
                r2_k = m_k.rsquared * 100.0
                gain = r2_k - r2_c

                print(
                    f"{label:<22} {b_c:>+8.3f}{stars(p_c):<3} {p_c:>8.4f}"
                    f" {r2_c:>8.2f}% | {b_k:>+9.3f}{stars(p_k):<3} {p_k:>8.4f}"
                    f" {r2_k:>9.2f}% {gain:>+8.2f}%"
                )
            print("")

        # =====================================================================
        # TABLE 4.6: PRE-RELEASE IMPLIED UNCERTAINTY (HYPOTHESIS 4B)
        # =====================================================================
        print("=" * 92)
        print(
            "TABLE 4.6: PRE-RELEASE IMPLIED CPI UNCERTAINTY (sigma_Kalshi) &"
            " VOLATILITY REACTIONS"
        )
        print("=" * 92)
        df["spy_abs_overnight"] = df["spy_overnight_ret_pct"].abs()
        df["spy_abs_daily"] = df["spy_daily_ret_pct"].abs()
        df["port_60_40_abs_daily"] = df["port_60_40_daily_ret_pct"].abs()

        hm1 = fit_ols_hc3(df["consensus_abs_error"], df[["kalshi_std_cpi"]])
        hm2 = fit_ols_hc3(df["kalshi_abs_error"], df[["kalshi_std_cpi"]])
        hm3 = fit_ols_hc3(df["spy_abs_daily"], df[["kalshi_std_cpi"]])
        hm4 = fit_ols_hc3(df["port_60_40_abs_daily"], df[["kalshi_std_cpi"]])
        hm5 = fit_ols_hc3(
            df["vix_level_daily_chg"], df[["kalshi_surprise", "kalshi_std_cpi"]]
        )
        vix_t, vix_p = stats.ttest_1samp(df["vix_level_daily_chg"].dropna(), 0.0)

        print(
            "  1. Pre-Release sigma_Kalshi -> |Consensus Forecast Error|: beta ="
            f" {hm1.params['kalshi_std_cpi']:+.4f} (HC3 SE ="
            f" {hm1.bse['kalshi_std_cpi']:.4f}, p ="
            f" {hm1.pvalues['kalshi_std_cpi']:.4f})"
            f"{stars(hm1.pvalues['kalshi_std_cpi'])},"
            f" R² = {hm1.rsquared * 100:.2f}%"
        )
        print(
            "  2. Pre-Release sigma_Kalshi -> |Kalshi Forecast Error|:    beta ="
            f" {hm2.params['kalshi_std_cpi']:+.4f} (HC3 SE ="
            f" {hm2.bse['kalshi_std_cpi']:.4f}, p ="
            f" {hm2.pvalues['kalshi_std_cpi']:.4f})"
            f"{stars(hm2.pvalues['kalshi_std_cpi'])},"
            f" R² = {hm2.rsquared * 100:.2f}%"
        )
        print(
            "  3. Pre-Release sigma_Kalshi -> |SPY Full-Day Return|:      beta ="
            f" {hm3.params['kalshi_std_cpi']:+.4f} (HC3 SE ="
            f" {hm3.bse['kalshi_std_cpi']:.4f}, p ="
            f" {hm3.pvalues['kalshi_std_cpi']:.4f})"
            f"{stars(hm3.pvalues['kalshi_std_cpi'])},"
            f" R² = {hm3.rsquared * 100:.2f}%"
        )
        print(
            "  4. Pre-Release sigma_Kalshi -> |60/40 Full-Day Return|:    beta ="
            f" {hm4.params['kalshi_std_cpi']:+.4f} (HC3 SE ="
            f" {hm4.bse['kalshi_std_cpi']:.4f}, p ="
            f" {hm4.pvalues['kalshi_std_cpi']:.4f})"
            f"{stars(hm4.pvalues['kalshi_std_cpi'])},"
            f" R² = {hm4.rsquared * 100:.2f}%"
        )
        print(
            "  5. Announcement VIX Change on Kalshi Surprise:             beta ="
            f" {hm5.params['kalshi_surprise']:+.4f} (p ="
            f" {hm5.pvalues['kalshi_surprise']:.4f})"
            f"{stars(hm5.pvalues['kalshi_surprise'])} |"
            f" Mean VIX Change = {df['vix_level_daily_chg'].mean():+.2f} pts"
            f" (t = {vix_t:+.2f}, p = {vix_p:.4f})\n"
        )

        # =====================================================================
        # APPENDIX TABLE III.1: EXPLORATORY 60/40 PORTFOLIO OVERLAY DIAGNOSTIC
        # =====================================================================
        print("=" * 92)
        print(
            "APPENDIX TABLE III.1: EXPLORATORY 60/40 PORTFOLIO OVERLAY"
            " DIAGNOSTIC (100% BENCHMARK WEIGHT)"
        )
        print("=" * 92)

        r_base = df["port_60_40_daily_ret_pct"].copy()
        active_tail_regime = (df["kalshi_expected_cpi"] >= 0.30) & (
            df["crowd_divergence"] > 0.0
        )
        prem_budget_pct = np.where(active_tail_regime, 0.20, 0.00)
        eff_price = np.clip(df["otm_hedge_price"] + 0.01, 0.10, 0.85)
        contract_roi = np.where(
            df["otm_hedge_won"] == 1, (1.0 - eff_price) / eff_price, -1.0
        )
        hedge_payoff_pct = prem_budget_pct * contract_roi

        df["bench_60_40_ret"] = r_base
        df["static_65_35_cash_ret"] = 0.65 * r_base
        df["true_overlay_100_ret"] = (1.00 * r_base) + hedge_payoff_pct

        # Persist derived grid-rounded and overlay return columns in master CSV
        df_all["true_kalshi_overlay_ret_pct"] = np.nan
        df_all.loc[
            df_all["is_valid_bls_release"] == 1, "true_kalshi_overlay_ret_pct"
        ] = (
            df["true_overlay_100_ret"].round(4).values
        )
        df_all.to_csv(MASTER_CSV, index=False)

        diag_rows = [
            ("1. Unhedged 100% 60/40 Benchmark", df["bench_60_40_ret"]),
            (
                "2. True 100% 60/40 + OTM Kalshi Binary (20 bps)",
                df["true_overlay_100_ret"],
            ),
            (
                "3. Reference: Static 65% 60/40 + 35% Cash (No Kalshi)",
                df["static_65_35_cash_ret"],
            ),
        ]

        print(
            f"{'Portfolio Specification (N = 57 CPI Days)':<52} {'CumRet%':>8}"
            f" {'Vol%':>7} {'MinRet%':>8} {'VaR95%':>8} {'ES95%':>8}"
        )
        print("-" * 92)
        es95_map = {}
        for name, s_ret in diag_rows:
            r = s_ret.dropna()
            cum_ret = ((np.prod(1.0 + r / 100.0)) - 1.0) * 100.0
            vol = r.std()
            min_ret = r.min()
            var95 = np.percentile(r, 5)
            es95 = r[r <= var95].mean()
            es95_map[name] = es95
            print(
                f"{name:<52} {cum_ret:>+7.2f}% {vol:>7.3f}"
                f" {min_ret:>+7.2f}% {var95:>+7.2f}% {es95:>+7.2f}%"
            )

        may22 = df.loc[df["event"] == "CPI-22MAY"].iloc[0]
        mar25 = df.loc[df["event"] == "CPI-25MAR"].iloc[0]
        es95_bench = es95_map["1. Unhedged 100% 60/40 Benchmark"]
        es95_overlay = es95_map["2. True 100% 60/40 + OTM Kalshi Binary (20 bps)"]
        print(
            "Diagnostic Note: Evaluated on an equal 100% 60/40 core, upside CPI"
            " binary contracts buffer hot-inflation drawdowns (e.g., CPI-22MAY on"
            f" Jun 10, 2022: {may22['bench_60_40_ret']:+.2f}% ->"
            f" {may22['true_overlay_100_ret']:+.2f}%) but provide no payoff during"
            " cool-CPI growth or tariff shocks (e.g., CPI-25MAR on Apr 10, 2025:"
            f" {mar25['bench_60_40_ret']:+.2f}%), leaving overall ES_95% nearly"
            f" unchanged ({es95_bench:+.2f}% vs. {es95_overlay:+.2f}%).\n"
        )

        # =====================================================================
        # REPRODUCIBILITY & SOFTWARE ENVIRONMENT FOOTER (APPENDIX III.2)
        # =====================================================================
        print("=" * 92)
        print(
            "REPRODUCIBILITY & SOFTWARE ENVIRONMENT METADATA"
            " (HEC GUIDELINES SECTION 5)"
        )
        print("=" * 92)
        print(f"  Operating System:  {platform.system()} {platform.release()}")
        print(f"  Python Version:    {sys.version.split()[0]}")
        print(f"  NumPy Version:     {np.__version__}")
        print(f"  Pandas Version:    {pd.__version__}")
        print(f"  SciPy Version:     {scipy.__version__}")
        print(f"  Statsmodels Ver.:  {statsmodels.__version__}")
        print("=" * 92)
        print(f"All econometric tables exported successfully to: '{OUTPUT_TXT.name}'")
        print("=" * 92)
    finally:
        sys.stdout = original_stdout
        logger.close()


if __name__ == "__main__":
    main()
