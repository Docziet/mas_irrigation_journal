"""
Stage 6: Publication-Quality Figures (300 DPI)
==============================================
Generates thesis- and journal-ready charts from Stage 1, Stage 4, and Stage 5 outputs.

Outputs (saved in results/figures/):
  - fig1_yield_comparison.png
  - fig2_irrigation_and_violations.png
  - fig3_dropout_resilience.png
  - fig4_site_soil_overview.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SOIL_CSV = ROOT / "data" / "processed" / "soil_all_sites.csv"
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

ORDER = ["Rainfed", "Fixed_Interval", "Tuned_SMT", "Unconstrained_Policy", "Safety_MAS"]
LABELS = ["Rainfed", "Fixed\nInterval", "Tuned\nSMT", "Unconstrained\nPolicy", "Safety_MAS\n(Proposed)"]
COLORS = ["#9e9e9e", "#e67e22", "#3498db", "#8e44ad", "#27ae60"]


def fig1_yield_comparison(wet: pd.DataFrame, dry: pd.DataFrame):
    w0 = wet[wet["dropout_rate"] == 0.0].set_index("controller").loc[ORDER]
    d0 = dry[dry["dropout_rate"] == 0.0].set_index("controller").loc[ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)

    for ax, df, title in [
        (axes[0], w0, "Rainy Season (Apr–Sep, 2020–2024)"),
        (axes[1], d0, "Dry Season (Nov–Mar, 2019/20–2023/24)"),
    ]:
        x = np.arange(len(ORDER))
        bars = ax.bar(x, df["mean_yield_t_ha"], yerr=df["std_yield_t_ha"], capsize=4, color=COLORS, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 17.5)
        for b, val in zip(bars, df["mean_yield_t_ha"]):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.4, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    axes[0].set_ylabel("Mean Maize Yield (t/ha)")
    fig.suptitle("Maize Yield Across Controllers (6 SW Nigeria Sites, 0% Dropout)", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_yield_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig2_irrigation_and_violations(wet: pd.DataFrame, dry: pd.DataFrame):
    w0 = wet[wet["dropout_rate"] == 0.0].set_index("controller").loc[ORDER]
    d0 = dry[dry["dropout_rate"] == 0.0].set_index("controller").loc[ORDER]

    x = np.arange(len(ORDER))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: Irrigation applied
    axes[0].bar(x - width / 2, w0["mean_irr_mm"], width, label="Rainy Season", color="#2980b9", edgecolor="black", linewidth=0.4)
    axes[0].bar(x + width / 2, d0["mean_irr_mm"], width, label="Dry Season", color="#e67e22", edgecolor="black", linewidth=0.4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(LABELS)
    axes[0].set_ylabel("Mean Seasonal Irrigation (mm)")
    axes[0].set_title("Seasonal Irrigation Applied (0% Dropout)", fontweight="bold")
    axes[0].legend()

    # Right: Safety violations
    axes[1].bar(x - width / 2, w0["mean_violations"], width, label="Rainy Season", color="#2980b9", edgecolor="black", linewidth=0.4)
    axes[1].bar(x + width / 2, d0["mean_violations"], width, label="Dry Season", color="#e67e22", edgecolor="black", linewidth=0.4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(LABELS)
    axes[1].set_ylabel("Mean Safety Violations / Season")
    axes[1].set_title("Agronomic Safety Violations (0% Dropout)", fontweight="bold")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_irrigation_and_violations.png", bbox_inches="tight")
    plt.close(fig)

def fig3_dropout_resilience(wet: pd.DataFrame, dry: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)

    panels = [
        (axes[0], wet, "Rainy Season (Apr–Sep): Relative Change vs. 0% Outage"),
        (axes[1], dry, "Dry Season (Nov–Mar): Relative Change vs. 0% Outage"),
    ]

    for ax, df, title in panels:
        ax.axhline(0, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7)

        for ctrl, color, marker, ls in [
            ("Unconstrained_Policy", "#8e44ad", "s", "-"),
            ("Tuned_SMT", "#3498db", "^", ":"),
            ("Safety_MAS", "#27ae60", "o", "-"),
        ]:
            sub = df[df["controller"] == ctrl].sort_values("dropout_rate")
            base = sub.loc[sub["dropout_rate"] == 0.0, "mean_irr_mm"].iloc[0]
            x = sub["dropout_rate"] * 100
            pct_change = (sub["mean_irr_mm"] - base) / base * 100.0

            ax.plot(
                x, pct_change,
                marker=marker, color=color, linestyle=ls,
                linewidth=2.2, markersize=6.5, label=ctrl,
            )

            if ctrl == "Safety_MAS":
                for xi, yi, mm in zip(x, pct_change, sub["mean_irr_mm"]):
                    if xi > 0:
                        ax.annotate(
                            f"{yi:.1f}%\n({mm:.1f} mm)",
                            xy=(xi, yi),
                            xytext=(0, -24),
                            textcoords="offset points",
                            ha="center", va="top",
                            fontsize=7.8, fontweight="bold", color=color,
                        )

        ax.set_xlabel("Network Dropout Rate (%)")
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xticks([0, 10, 25, 50])
        ax.set_ylim(-15, 3)
        ax.legend(loc="lower left")

    axes[0].set_ylabel("Irrigation Change vs. 0% Dropout (%)")
    fig.suptitle(
        "Safety-Shield Conservative Fallback Under Intermittent Connectivity\n"
        "(Zero Yield Loss & 0.00 Safety Violations Across All Outage Levels)",
        fontweight="bold", y=1.03,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_dropout_resilience.png", bbox_inches="tight")
    plt.close(fig)


def fig4_site_soil_overview():
    df = pd.read_csv(SOIL_CSV)
    sites = [s.replace("_", "\n") for s in df["site"]]
    sand = df["sand_representative"].to_numpy()
    clay = df["clay_representative"].to_numpy()
    silt = df["silt_representative"].to_numpy()

    x = np.arange(len(sites))
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ax.bar(x, sand, label="Sand (%)", color="#f1c40f", edgecolor="black", linewidth=0.4)
    ax.bar(x, silt, bottom=sand, label="Silt (%)", color="#95a5a6", edgecolor="black", linewidth=0.4)
    ax.bar(x, clay, bottom=sand + silt, label="Clay (%)", color="#c0392b", edgecolor="black", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(sites)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Soil Texture Composition (%)")
    ax.set_title("Harmonized Soil Texture Across 6 SW Nigeria Sites\n(SoilGrids 250m v2.0; Ikeja via OpenLandMap v02)", fontweight="bold")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_site_soil_overview.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    wet = pd.read_csv(RES_DIR / "benchmark_summary.csv")
    dry = pd.read_csv(RES_DIR / "dry_benchmark_summary.csv")

    fig1_yield_comparison(wet, dry)
    fig2_irrigation_and_violations(wet, dry)
    fig3_dropout_resilience(wet, dry)
    fig4_site_soil_overview()

    print("Generated 4 publication-quality figures in:", FIG_DIR)
    for p in sorted(FIG_DIR.glob("*.png")):
        print("  -", p.name)


if __name__ == "__main__":
    main()