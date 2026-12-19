"""Step 4: Publication Figure Generation (300-DPI PNG and Vector PDF).

Thesis:
    Forecasting US Inflation with Prediction Markets: Evidence from Kalshi
Author:
    Ian Monin, MSc in Finance, HEC Lausanne (University of Lausanne)

Description:
    Generates all six empirical figures included in Chapters 3 and 4, exporting
    both 300-DPI PNG files in the script directory and publication-ready vector
    PDFs in 'figures/':
      - Figure 3.1: Discrete implied CPI distribution extraction (KXCPI-26MAR).
      - Figure 4.1: Contract-level probabilistic calibration and volume by decile.
      - Figure 4.2: Forecast errors and monthly contract volume across regimes.
      - Figure 4.3: Fair-Shiller (1990) forecast encompassing across regimes.
      - Figure 4.4: S&P 500 (SPY) reaction to Kalshi surprises (open vs. close).
      - Figure 4.5: Cross-asset overnight R^2 comparison and return sensitivities.

Inputs:
    - kalshi_KXCPI_settled_markets.csv
    - 01_kalshi_contract_level_calibration.csv
    - 02_master_thesis_dataset.csv

Outputs:
    - figure_3_1_methodology_cdf_pmf (.png and figures/*.pdf)
    - figure_4_1_calibration_and_liquidity (.png and figures/*.pdf)
    - figure_4_2_regimes_error_and_liquidity (.png and figures/*.pdf)
    - figure_4_3_encompassing_crowd_divergence (.png and figures/*.pdf)
    - figure_4_4_spy_overnight_vs_fullday (.png and figures/*.pdf)
    - figure_4_5_cross_asset_r2_and_betas (.png and figures/*.pdf)
"""

from pathlib import Path
import re

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

SCRIPT_DIR = Path(__file__).resolve().parent
FIG_PDF_DIR = SCRIPT_DIR / "figures"
RAW_CSV = SCRIPT_DIR / "kalshi_KXCPI_settled_markets.csv"
CONTRACT_CSV = SCRIPT_DIR / "01_kalshi_contract_level_calibration.csv"
MASTER_CSV = SCRIPT_DIR / "02_master_thesis_dataset.csv"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10.5,
        "axes.labelsize": 11,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.titlesize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def parse_strike(ticker: str) -> float:
    """Extract the numerical strike threshold k (%) from a Kalshi market ticker."""
    match = re.search(r"-T(-?N?\d+\.?\d*)", str(ticker))
    if match:
        return round(float(match.group(1).replace("N", "-")), 4)
    return np.nan


def save_dual(fig: plt.Figure, stem: str) -> None:
    """Save figure as 300-DPI PNG in script root and vector PDF in figures/."""
    FIG_PDF_DIR.mkdir(parents=True, exist_ok=True)
    png_path = SCRIPT_DIR / f"{stem}.png"
    pdf_path = FIG_PDF_DIR / f"{stem}.pdf"
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"--> Saved: {png_path.name}  &  figures/{pdf_path.name}")


# =============================================================================
# FIGURE 3.1: METHODOLOGY — SURVIVAL FUNCTION S(k) TO DISCRETE PMF (CPI-26MAR)
# =============================================================================
def plot_figure_3_1(raw_df: pd.DataFrame, master_df: pd.DataFrame) -> None:
    """Plot survival curve and recovered discrete PMF for KXCPI-26MAR."""
    sub = raw_df[raw_df["event_ticker"] == "KXCPI-26MAR"].copy()
    sub["strike"] = sub["market_ticker"].apply(parse_strike)
    sub["price"] = pd.to_numeric(sub["last_price_dollars"], errors="coerce")
    sub["vol"] = pd.to_numeric(sub["volume"], errors="coerce").fillna(0)
    sub = sub[(sub["vol"] > 0) & sub["strike"].notna()].sort_values("strike")

    strikes = sub["strike"].values
    surv = sub["price"].values

    outcomes = [strikes[0]]
    probs = [max(0.0, 1.0 - surv[0])]
    for i in range(len(strikes) - 1):
        outcomes.append(round(((strikes[i] + 0.1) + strikes[i + 1]) / 2.0, 4))
        probs.append(max(0.0, surv[i] - surv[i + 1]))
    outcomes.append(round(strikes[-1] + 0.1, 4))
    probs.append(max(0.0, surv[-1]))

    outcomes = np.array(outcomes)
    weights = np.array(probs) / np.sum(probs)
    mean_val = float(np.sum(outcomes * weights))

    mar26 = master_df.loc[master_df["event"] == "CPI-26MAR"].iloc[0]
    consensus_val = float(mar26["consensus_cpi"])
    actual_val = float(mar26["actual_cpi"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=300)

    ax1.step(
        strikes,
        surv,
        where="post",
        color="#1f77b4",
        linewidth=2.2,
        label="Kalshi Survival Curve $S(k) = P(\\mathrm{CPI} > k)$",
    )
    ax1.scatter(strikes, surv, color="#0d3d63", s=45, zorder=4)
    ax1.axhline(
        0.50,
        color="gray",
        linestyle=":",
        linewidth=1.1,
        alpha=0.8,
        label="Median Threshold ($p = 0.50$)",
    )
    ax1.set_title("Panel A: Traded Binary Strike Ladder (KXCPI-26MAR)")
    ax1.set_xlabel("Contract Threshold Strike $k$ (MoM CPI %)")
    ax1.set_ylabel("Implied Probability $P(\\mathrm{CPI} > k)$")
    ax1.set_ylim(-0.04, 1.06)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95)

    ax2.bar(
        outcomes,
        weights * 100.0,
        width=0.072,
        color="#2b5c8f",
        edgecolor="#0d3d63",
        alpha=0.85,
        label="Implied Outcome Probability (%)",
    )
    ax2.axvline(
        consensus_val,
        color="#d62728",
        linestyle="--",
        linewidth=2.0,
        label=f"Economist Consensus ({consensus_val:.2f}%)",
    )
    ax2.axvline(
        mean_val,
        color="#2ca02c",
        linestyle="-",
        linewidth=2.5,
        label=f"Kalshi Expected Mean ({mean_val:.3f}%)",
    )
    ax2.axvline(
        actual_val,
        color="black",
        linestyle=":",
        linewidth=2.2,
        label=f"Actual BLS Realization ({actual_val:.2f}%)",
    )

    ax2.set_title("Panel B: Extracted Implied Probability Mass Function (PMF)")
    ax2.set_xlabel("Headline MoM CPI Realization (%)")
    ax2.set_ylabel("Implied Probability Mass (%)")
    ax2.set_xlim(0.20, 1.32)
    ax2.set_ylim(0, 48)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.6,
    )

    plt.tight_layout()
    save_dual(fig, "figure_3_1_methodology_cdf_pmf")


# =============================================================================
# FIGURE 4.1: CONTRACT-LEVEL CALIBRATION & VOLUME DISTRIBUTION (N = 461)
# =============================================================================
def plot_figure_4_1(contracts: pd.DataFrame) -> None:
    """Plot decile calibration curve and trading volume across traded contracts."""
    grp = (
        contracts.groupby("prob_decile", observed=False)
        .agg(
            n=("outcome_binary", "count"),
            mean_p=("last_price_clean", "mean"),
            hit_rate=("outcome_binary", "mean"),
            se_hit=(
                "outcome_binary",
                lambda x: np.sqrt(x.mean() * (1 - x.mean()) / max(len(x), 1)),
            ),
            vol_millions=("volume_clean", lambda x: x.sum() / 1e6),
        )
        .reset_index()
    )

    cal_ols = sm.OLS(
        contracts["outcome_binary"],
        sm.add_constant(contracts["last_price_clean"]),
    ).fit(cov_type="HC3")
    a_cal = cal_ols.params["const"]
    b_cal = cal_ols.params["last_price_clean"]
    r2_cal = cal_ols.rsquared

    brier = float(contracts["brier_score"].mean())
    base_rate = float(contracts["outcome_binary"].mean())
    bss_pct = (1.0 - brier / (base_rate * (1.0 - base_rate))) * 100.0
    wald_hc3 = cal_ols.wald_test(
        "(const = 0), (last_price_clean = 1)", scalar=True
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0), dpi=300)

    ax1.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label="45° Perfect Calibration ($y = p$)",
    )
    x_line = np.linspace(0, 1, 100)
    ax1.plot(
        x_line,
        a_cal + b_cal * x_line,
        color="#d62728",
        linewidth=1.8,
        label=(
            f"OLS Fit ($\\alpha={a_cal:.3f}, \\beta={b_cal:.3f},"
            f" R^2={r2_cal:.3f}$)"
        ),
    )
    ax1.errorbar(
        grp["mean_p"],
        grp["hit_rate"],
        yerr=1.96 * grp["se_hit"],
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=1.2,
        capsize=3,
        markersize=6.5,
        label=f"Empirical Decile Hit Rate ($N={len(contracts)}$)",
        zorder=4,
    )

    stats_box = (
        "Contract-Level Calibration:\n"
        f"Brier Score = {brier:.4f}\n"
        f"Brier Skill Score = {bss_pct:.1f}%\n"
        f"Wald $\\chi^2(2) = {float(wald_hc3.statistic):.2f}$"
        f" ($p = {float(wald_hc3.pvalue):.3f}$)"
    )
    ax1.text(
        0.04,
        0.93,
        stats_box,
        transform=ax1.transAxes,
        fontsize=8.9,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#bbbbbb"
        ),
    )

    ax1.set_title("Panel A: Probabilistic Calibration Curve Across Deciles")
    ax1.set_xlabel("Kalshi Pre-Release Implied Probability ($p_{i,t}$)")
    ax1.set_ylabel("Empirical Settlement Frequency ($\\bar{y}_{i,t}$)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.05, 1.06)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.5,
    )

    # Panel B: Cumulative contract volume and strike counts across deciles
    x_pos = np.arange(len(grp))
    bars = ax2.bar(
        x_pos,
        grp["vol_millions"],
        width=0.64,
        color="#2b5c8f",
        edgecolor="#0d3d63",
        alpha=0.86,
        label="Cumulative Trading Volume (Millions of Contracts)",
    )
    for bar, n_val in zip(bars, grp["n"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.14,
            f"n={n_val}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#222222",
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(grp["prob_decile"], rotation=35, ha="right")
    ax2.set_title("Panel B: Trading Volume & Contract Count by Probability Decile")
    ax2.set_xlabel("Implied Probability Decile ($p_{i,t}$)")
    ax2.set_ylabel("Cumulative Volume (Millions of Contracts)")
    ax2.set_ylim(0, grp["vol_millions"].max() * 1.24)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.5,
    )

    plt.tight_layout()
    save_dual(fig, "figure_4_1_calibration_and_liquidity")


# =============================================================================
# FIGURE 4.2: THREE STRUCTURAL REGIMES — ERROR EVOLUTION & VOLUME EXPANSION
# =============================================================================
def plot_figure_4_2(df: pd.DataFrame) -> None:
    """Plot rolling MAE and monthly trading volume across maturity regimes."""
    sub = df[df["is_valid_bls_release"] == 1].copy()
    sub["release_date"] = pd.to_datetime(sub["release_date"])
    sub = sub.sort_values("release_date").reset_index(drop=True)

    sub["k_roll6"] = sub["kalshi_abs_error"].rolling(6, min_periods=3).mean()
    sub["c_roll6"] = sub["consensus_abs_error"].rolling(6, min_periods=3).mean()

    r2_dt = pd.to_datetime("2023-01-01")
    r3_dt = pd.to_datetime("2025-05-01")
    r1 = sub[sub["release_date"] < r2_dt]
    r2 = sub[(sub["release_date"] >= r2_dt) & (sub["release_date"] < r3_dt)]
    r3 = sub[sub["release_date"] >= r3_dt]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.2, 7.8), dpi=300, sharex=True, height_ratios=[1.28, 1.0]
    )

    ax1.scatter(
        sub["release_date"],
        sub["kalshi_abs_error"],
        color="#1f77b4",
        alpha=0.38,
        s=30,
        label="Kalshi Monthly $|\\mathrm{Error}|$",
    )
    ax1.plot(
        sub["release_date"],
        sub["k_roll6"],
        color="#1f77b4",
        linewidth=2.3,
        label="Kalshi 6-Release Rolling MAE",
    )
    ax1.plot(
        sub["release_date"],
        sub["c_roll6"],
        color="#d62728",
        linewidth=2.0,
        linestyle="--",
        label="Consensus 6-Release Rolling MAE",
    )

    for ax in (ax1, ax2):
        ax.axvline(r2_dt, color="#444444", linestyle=":", linewidth=1.4)
        ax.axvline(r3_dt, color="#1b7837", linestyle="--", linewidth=1.6)

    ax1.text(
        pd.to_datetime("2021-12-10"),
        0.32,
        f"Regime 1 (2021–2022, N={len(r1)}):\n"
        "Early Retail & Inflation Surge\n"
        f"(Kalshi MAE: {r1['kalshi_abs_error'].mean():.3f}% vs"
        f" Cons {r1['consensus_abs_error'].mean():.3f}%)",
        fontsize=8.4,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="#bbbbbb",
            alpha=0.95,
        ),
    )
    ax1.text(
        pd.to_datetime("2023-05-15"),
        0.32,
        f"Regime 2 (2023–Apr 2025, N={len(r2)}):\n"
        "Disinflation Consolidation\n"
        f"(Kalshi MAE: {r2['kalshi_abs_error'].mean():.3f}% vs"
        f" Cons {r2['consensus_abs_error'].mean():.3f}%)",
        fontsize=8.4,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="#bbbbbb",
            alpha=0.95,
        ),
    )
    ax1.text(
        pd.to_datetime("2025-05-20"),
        0.32,
        f"Regime 3 (May 2025–2026, N={len(r3)}):\n"
        "Post-CFTC High-Volume Regime\n"
        f"(Kalshi MAE: {r3['kalshi_abs_error'].mean():.3f}% vs"
        f" Cons {r3['consensus_abs_error'].mean():.3f}%)",
        fontsize=8.4,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#e8f5e9",
            edgecolor="#1b7837",
            alpha=0.95,
        ),
    )

    ax1.set_title(
        f"Panel A: Forecast Error Across Market Maturity Regimes (N = {len(sub)})",
        pad=10,
    )
    ax1.set_ylabel("Absolute Forecast Error ($|\\mathrm{Error}|$, %)")
    ax1.set_ylim(-0.015, 0.52)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    ax2.bar(
        sub["release_date"],
        sub["total_volume"] / 1000.0,
        width=20,
        color="#2ca02c",
        edgecolor="#1b7837",
        alpha=0.82,
        label="Monthly Kalshi CPI Volume ('000s of Contracts)",
    )
    ax2.annotate(
        "May 2025 CFTC Appeal Dismissed\n& Institutional Participation\n"
        "(Volume > 2.1M Contracts)",
        xy=(pd.to_datetime("2025-05-13"), 2162),
        xytext=(pd.to_datetime("2023-06-15"), 1650),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
        fontsize=8.7,
        bbox=dict(
            boxstyle="round,pad=0.35", facecolor="white", edgecolor="#999999"
        ),
    )

    ax2.set_title(
        "Panel B: Monthly Contract Trading Volume (Thousands of Contracts)"
    )
    ax2.set_ylabel("Monthly Volume ('000s)")
    ax2.set_xlabel("Official BLS CPI Release Date")
    ax2.set_ylim(0, 2480)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate(rotation=25)

    plt.tight_layout()
    save_dual(fig, "figure_4_2_regimes_error_and_liquidity")


# =============================================================================
# FIGURE 4.3: FAIR-SHILLER ENCOMPASSING — EARLY LAUNCH VS. MATURE MARKET
# =============================================================================
def plot_figure_4_3(df: pd.DataFrame) -> None:
    """Plot Fair-Shiller forecast encompassing across early and mature regimes."""
    sub = df[df["is_valid_bls_release"] == 1].copy()
    sub["rel_dt"] = pd.to_datetime(sub["release_date"])

    early = sub[sub["rel_dt"] < pd.to_datetime("2023-01-01")].copy()
    mature = sub[sub["rel_dt"] >= pd.to_datetime("2023-01-01")].copy()
    mat_r2 = mature[mature["rel_dt"] < pd.to_datetime("2025-05-01")]
    mat_r3 = mature[mature["rel_dt"] >= pd.to_datetime("2025-05-01")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2), dpi=300)

    # Panel A: 2021-2022 Early Retail Launch (N = 14)
    X1 = sm.add_constant(early["crowd_divergence"])
    m1_hc3 = sm.OLS(early["consensus_surprise"], X1).fit(cov_type="HC3")
    m1_ols = sm.OLS(early["consensus_surprise"], X1).fit()

    ax1.scatter(
        early["crowd_divergence"],
        early["consensus_surprise"],
        color="#7f7f7f",
        edgecolor="#333333",
        s=55,
        alpha=0.82,
        label=f"2021–2022 Releases ($N={len(early)}$)",
        zorder=3,
    )
    xg1 = np.linspace(-0.14, 0.28, 100)
    p1 = m1_ols.get_prediction(sm.add_constant(xg1)).summary_frame(alpha=0.05)
    ax1.plot(
        xg1,
        p1["mean"],
        color="#555555",
        linestyle="--",
        linewidth=1.9,
        label="OLS Fit (Insignificant)",
    )
    ax1.fill_between(
        xg1, p1["mean_ci_lower"], p1["mean_ci_upper"], color="#888888", alpha=0.14
    )
    ax1.plot(
        [-0.14, 0.28],
        [-0.14, 0.28],
        color="#bbbbbb",
        linestyle=":",
        linewidth=1.3,
        label="45° Full Encompassing ($\\gamma = 1$)",
    )
    ax1.axhline(0, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)
    ax1.axvline(0, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)

    box1 = (
        "Fair–Shiller OLS (HC3):\n"
        f"$\\gamma = {m1_hc3.params['crowd_divergence']:+.2f}$"
        f" ($p = {m1_hc3.pvalues['crowd_divergence']:.3f}$)\n"
        f"$R^2 = {m1_hc3.rsquared * 100:.2f}\\%$"
    )
    ax1.text(
        0.04,
        0.93,
        box1,
        transform=ax1.transAxes,
        fontsize=8.9,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.38", facecolor="#f8f9fa", edgecolor="#bbbbbb"
        ),
    )
    ax1.set_title(f"Panel A: Early Retail Launch (2021–2022, $N = {len(early)}$)")
    ax1.set_xlabel(
        "Pre-Release Crowd Divergence ($\\mathrm{Kalshi}_t -"
        " \\mathrm{Consensus}_t$, %)"
    )
    ax1.set_ylabel(
        "Subsequent Consensus Error ($\\mathrm{Actual}_t -"
        " \\mathrm{Consensus}_t$, %)"
    )
    ax1.set_xlim(-0.15, 0.29)
    ax1.set_ylim(-0.36, 0.42)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.4,
    )

    # Panel B: 2023-2026 Mature Regulated Market (N = 43)
    X2 = sm.add_constant(mature["crowd_divergence"])
    m2_hc3 = sm.OLS(mature["consensus_surprise"], X2).fit(cov_type="HC3")
    m2_ols = sm.OLS(mature["consensus_surprise"], X2).fit()

    m3_r2_pct = (
        sm.OLS(
            mat_r3["consensus_surprise"],
            sm.add_constant(mat_r3["crowd_divergence"]),
        )
        .fit()
        .rsquared
        * 100.0
    )

    ax2.scatter(
        mat_r2["crowd_divergence"],
        mat_r2["consensus_surprise"],
        color="#1f77b4",
        edgecolor="#0d3d63",
        s=52,
        alpha=0.80,
        label=f"Regime 2: 2023–Apr 2025 ($N={len(mat_r2)}$)",
        zorder=3,
    )
    ax2.scatter(
        mat_r3["crowd_divergence"],
        mat_r3["consensus_surprise"],
        marker="D",
        color="#2ca02c",
        edgecolor="#1b5e20",
        s=52,
        alpha=0.88,
        label=f"Regime 3: May 2025–Aug 2026 ($N={len(mat_r3)}$)",
        zorder=4,
    )

    xg2 = np.linspace(-0.135, 0.125, 100)
    p2 = m2_ols.get_prediction(sm.add_constant(xg2)).summary_frame(alpha=0.05)
    ax2.plot(
        xg2,
        p2["mean"],
        color="#d62728",
        linewidth=2.2,
        label="OLS Encompassing Line",
        zorder=5,
    )
    ax2.fill_between(
        xg2,
        p2["mean_ci_lower"],
        p2["mean_ci_upper"],
        color="#d62728",
        alpha=0.15,
        label="95% Confidence Band",
    )
    ax2.plot(
        [-0.135, 0.125],
        [-0.135, 0.125],
        color="#666666",
        linestyle=":",
        linewidth=1.3,
        label="45° Full Encompassing ($\\gamma = 1$)",
    )
    ax2.axhline(0, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)
    ax2.axvline(0, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)

    p_mat = float(m2_hc3.pvalues["crowd_divergence"])
    p_mat_str = "p < 0.0001^{***}" if p_mat < 0.0001 else f"p = {p_mat:.4f}"
    box2 = (
        "Fair–Shiller OLS (HC3):\n"
        f"$\\gamma = {m2_hc3.params['crowd_divergence']:+.2f}$"
        f" (${p_mat_str}$)\n"
        f"$R^2 = {m2_hc3.rsquared * 100:.2f}\\%$\n"
        f"(Post-May 2025 $R^2 = {m3_r2_pct:.2f}\\%$)"
    )
    ax2.text(
        0.04,
        0.95,
        box2,
        transform=ax2.transAxes,
        fontsize=8.8,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.36", facecolor="#f8f9fa", edgecolor="#999999"
        ),
    )

    ax2.set_title(f"Panel B: Mature Market (2023–Aug 2026, $N = {len(mature)}$)")
    ax2.set_xlabel(
        "Pre-Release Crowd Divergence ($\\mathrm{Kalshi}_t -"
        " \\mathrm{Consensus}_t$, %)"
    )
    ax2.set_ylabel(
        "Subsequent Consensus Error ($\\mathrm{Actual}_t -"
        " \\mathrm{Consensus}_t$, %)"
    )
    ax2.set_xlim(-0.145, 0.145)
    ax2.set_ylim(-0.35, 0.34)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=7.9,
    )

    plt.tight_layout()
    save_dual(fig, "figure_4_3_encompassing_crowd_divergence")


# =============================================================================
# FIGURE 4.4: S&P 500 OVERNIGHT GAP VS. FULL-DAY REACTION TO KALSHI SURPRISES
# =============================================================================
def plot_figure_4_4(df: pd.DataFrame) -> None:
    """Plot SPY overnight opening-gap and full-day reactions to Kalshi surprises."""
    sub = df[df["is_valid_bls_release"] == 1].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.4), dpi=300)

    panels = [
        (
            ax1,
            "spy_overnight_ret_pct",
            "Panel A: S&P 500 Overnight Gap (Close$_{t-1}$ $\\to$ Open$_t$)",
            "SPY Overnight Return at 9:30 AM ET (%)",
            (-3.6, 4.4),
        ),
        (
            ax2,
            "spy_daily_ret_pct",
            "Panel B: S&P 500 Full Day (Close$_{t-1}$ $\\to$ Close$_t$)",
            "SPY Full-Day Return at 4:00 PM ET (%)",
            (-5.2, 6.4),
        ),
    ]

    for ax, y_col, title, ylabel, ylims in panels:
        X = sm.add_constant(sub["kalshi_surprise"])
        model_hc3 = sm.OLS(sub[y_col], X).fit(cov_type="HC3")
        model_ols = sm.OLS(sub[y_col], X).fit()

        alpha = model_hc3.params["const"]
        beta = model_hc3.params["kalshi_surprise"]
        pval = model_hc3.pvalues["kalshi_surprise"]
        r2 = model_hc3.rsquared

        ax.scatter(
            sub["kalshi_surprise"],
            sub[y_col],
            color="#1f77b4",
            edgecolor="#0d3d63",
            s=50,
            alpha=0.78,
            label=f"CPI Releases ($N={len(sub)}$)",
            zorder=3,
        )

        x_grid = np.linspace(
            sub["kalshi_surprise"].min() - 0.04,
            sub["kalshi_surprise"].max() + 0.04,
            100,
        )
        pred = model_ols.get_prediction(sm.add_constant(x_grid)).summary_frame(
            alpha=0.05
        )

        ax.plot(
            x_grid,
            pred["mean"],
            color="#d62728",
            linewidth=2.2,
            label="OLS Regression Trendline",
            zorder=4,
        )
        ax.fill_between(
            x_grid,
            pred["mean_ci_lower"],
            pred["mean_ci_upper"],
            color="#d62728",
            alpha=0.15,
            label="95% Confidence Band",
        )

        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

        star_str = (
            "***" if pval < 0.01 else ("**" if pval < 0.05 else ("*" if pval < 0.10 else ""))
        )
        stats_txt = (
            "HC3 Robust OLS:\n"
            f"$y = {beta:.2f}x + ({alpha:+.2f})$\n"
            f"$R^2 = {r2 * 100:.2f}\\%$\n"
            f"$p = {pval:.4f}${star_str}"
        )
        ax.text(
            0.63,
            0.61,
            stats_txt,
            transform=ax.transAxes,
            fontsize=9.0,
            verticalalignment="top",
            bbox=dict(
                boxstyle="round,pad=0.38",
                facecolor="#f8f9fa",
                edgecolor="#999999",
                alpha=0.95,
            ),
        )

        ax.set_title(title)
        ax.set_xlabel(
            "Kalshi Inflation Surprise ($\\mathrm{Actual}_t -"
            " \\mathrm{Kalshi}_t$, in %)"
        )
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.37, 0.45)
        ax.set_ylim(*ylims)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(
            loc="upper right",
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            fontsize=8.6,
        )

    oct22 = sub[sub["event"] == "CPI-22OCT"].iloc[0]
    aug22 = sub[sub["event"] == "CPI-22AUG"].iloc[0]

    ax2.annotate(
        f"Oct 2022 Cool Print\n(SPY {oct22['spy_daily_ret_pct']:+.2f}%)",
        xy=(oct22["kalshi_surprise"], oct22["spy_daily_ret_pct"]),
        xytext=(-0.34, 3.8),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
        fontsize=8.5,
        bbox=dict(
            boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc"
        ),
    )
    ax2.annotate(
        f"Aug 2022 Hot Shock\n(SPY {aug22['spy_daily_ret_pct']:+.2f}%)",
        xy=(aug22["kalshi_surprise"], aug22["spy_daily_ret_pct"]),
        xytext=(-0.10, -4.6),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
        fontsize=8.5,
        bbox=dict(
            boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc"
        ),
    )

    plt.tight_layout()
    save_dual(fig, "figure_4_4_spy_overnight_vs_fullday")


# =============================================================================
# FIGURE 4.5: CROSS-ASSET OVERNIGHT EXPLANATORY POWER (R²) & SENSITIVITY (BETA)
# =============================================================================
def plot_figure_4_5(df: pd.DataFrame) -> None:
    """Plot cross-asset 9:30 AM ET overnight R^2 comparison and Kalshi betas."""
    sub = df[df["is_valid_bls_release"] == 1].copy()

    assets = [
        ("qqq", "Nasdaq 100 (QQQ)"),
        ("xlre", "Real Estate (XLRE)"),
        ("iwm", "Russell 2000 (IWM)"),
        ("spy", "S&P 500 (SPY)"),
        ("port_60_40", "60/40 Portfolio"),
        ("ief", "7-10Y Treasury (IEF)"),
        ("tlt", "20+Y Treasury (TLT)"),
        ("shy", "1-3Y Treasury (SHY)"),
    ]

    labels = [a[1] for a in assets]
    r2_k_ov, r2_c_ov = [], []
    beta_k_ov, se_k_ov = [], []

    for prefix, _ in assets:
        mk_o = sm.OLS(
            sub[f"{prefix}_overnight_ret_pct"],
            sm.add_constant(sub["kalshi_surprise"]),
        ).fit(cov_type="HC3")
        mc_o = sm.OLS(
            sub[f"{prefix}_overnight_ret_pct"],
            sm.add_constant(sub["consensus_surprise"]),
        ).fit(cov_type="HC3")
        beta_k_ov.append(mk_o.params["kalshi_surprise"])
        se_k_ov.append(mk_o.bse["kalshi_surprise"])
        r2_k_ov.append(mk_o.rsquared * 100.0)
        r2_c_ov.append(mc_o.rsquared * 100.0)

    y_pos = np.arange(len(labels))
    height = 0.36

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 5.2), dpi=300, sharey=True
    )

    ax1.barh(
        y_pos - height / 2,
        r2_k_ov,
        height,
        color="#1f77b4",
        edgecolor="#0d3d63",
        label="Kalshi Surprise $R^2$ (%)",
    )
    ax1.barh(
        y_pos + height / 2,
        r2_c_ov,
        height,
        color="#d62728",
        edgecolor="#7f1718",
        alpha=0.82,
        label="Consensus Surprise $R^2$ (%)",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_title("Panel A: 9:30 AM ET Opening-Gap Variance Explained ($R^2$, %)")
    ax1.set_xlabel("Overnight OLS $R^2$ (Close$_{t-1} \\to$ Open$_t$, %)")
    ax1.set_xlim(0, 66)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.46),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    ax2.errorbar(
        beta_k_ov,
        y_pos,
        xerr=1.96 * np.array(se_k_ov),
        fmt="s",
        color="#1f77b4",
        ecolor="#0d3d63",
        elinewidth=1.8,
        capsize=4,
        markersize=7,
        label="Kalshi Overnight $\\beta$ ($\\pm 95\\%$ HC3 CI)",
    )
    ax2.axvline(0, color="black", linestyle=":", linewidth=1.0)
    ax2.set_title(
        "Panel B: Overnight Return Sensitivity ($\\beta$, % per 1% Shock)"
    )
    ax2.set_xlabel("Estimated Slope Coefficient $\\beta_{\\mathrm{Kalshi}}$")
    ax2.set_xlim(-11.8, 0.8)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    plt.tight_layout()
    save_dual(fig, "figure_4_5_cross_asset_r2_and_betas")


def main() -> None:
    """Load replication datasets and export all six thesis figures."""
    for path in (RAW_CSV, CONTRACT_CSV, MASTER_CSV):
        if not path.exists():
            raise FileNotFoundError(
                f"Required input file '{path.name}' not found in {SCRIPT_DIR}."
            )

    print("=" * 78)
    print(" GENERATING THESIS FIGURES (300-DPI PNG AND VECTOR PDF)")
    print("=" * 78)

    raw_df = pd.read_csv(RAW_CSV)
    contracts = pd.read_csv(CONTRACT_CSV)
    master_df = pd.read_csv(MASTER_CSV)

    plot_figure_3_1(raw_df, master_df)
    plot_figure_4_1(contracts)
    plot_figure_4_2(master_df)
    plot_figure_4_3(master_df)
    plot_figure_4_4(master_df)
    plot_figure_4_5(master_df)

    print("=" * 78)
    print(" All 6 figures saved as 300-DPI PNGs and vector PDFs in 'figures/'.")
    print("=" * 78)


if __name__ == "__main__":
    main()
