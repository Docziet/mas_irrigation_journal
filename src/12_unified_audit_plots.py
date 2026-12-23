"""
Stage 12: Generate Unified Publication Figures from Stage 11 Multi-Seed Audit
=============================================================================
Outputs (300 DPI):
  - results/figures/fig6_unified_drainage_and_irrigation.png
  - results/figures/fig7_rule_activations.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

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

summary = pd.read_csv(RES_DIR / "stage11_unified_summary.csv")
act = pd.read_csv(RES_DIR / "stage11_rule_activations.csv")

# ---------------------------------------------------------------------------
# Figure 6: Unified Multi-Seed Deep Percolation & Irrigation (n=125 runs/pt)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))

styles = [
    ("Tuned_SMT_Stale", "#e67e22", "s", "Tuned_SMT_Stale (No Shield)"),
    ("Unconstrained_Stale", "#8e44ad", "^", "Unconstrained_Stale (No Shield)"),
    ("Safety_MAS", "#27ae60", "o", "Safety_MAS (With Rule 3 Fallback)"),
]

# Panel (a): Deep Percolation (mean ± SE across n=125 runs)
ax = axes[0]
for ctrl, color, marker, label in styles:
    sub = summary[summary["controller"] == ctrl].sort_values("dropout_rate")
    x = sub["dropout_rate"] * 100
    y = sub["mean_deep_perc"]
    se = sub["sd_deep_perc"] / np.sqrt(sub["n_runs"])
    ax.errorbar(
        x, y, yerr=se, marker=marker, color=color, linewidth=2.2,
        markersize=6.5, capsize=3.5, label=label,
    )

ax.annotate(
    "vs. Tuned_SMT: −8.6%\nvs. Unconstr.: −3.8%\n(p_Holm ≤ 0.0006, n=25)",
    xy=(25, 56.823), xytext=(25, 45.0),
    ha="center", fontsize=7.2, fontweight="bold", color="#27ae60",
)
ax.annotate(
    "vs. Tuned_SMT: −22.7%\nvs. Unconstr.: −15.9%\n(p_Holm = 1e-6, n=25)",
    xy=(50, 57.490), xytext=(44.5, 45.0),
    ha="center", fontsize=7.2, fontweight="bold", color="#27ae60",
)

ax.set_xlabel("Network Dropout Rate (%)")
ax.set_ylabel("AquaCrop Deep Percolation (mm, mean ± SE)")
ax.set_title("(a) Subsurface Drainage Waste (n = 125 runs/point)", fontweight="bold")
ax.set_xticks([0, 25, 50])
ax.set_ylim(42, 84)
ax.legend(loc="upper left")

# Panel (b): Seasonal Irrigation Applied (mean ± SE across n=125 runs)
ax = axes[1]
for ctrl, color, marker, label in styles:
    sub = summary[summary["controller"] == ctrl].sort_values("dropout_rate")
    x = sub["dropout_rate"] * 100
    y = sub["mean_irr"]
    se = sub["sd_irr"] / np.sqrt(sub["n_runs"])
    ax.errorbar(
        x, y, yerr=se, marker=marker, color=color, linewidth=2.2,
        markersize=6.5, capsize=3.5, label=label,
    )

ax.annotate(
    "−12.5 mm vs. Tuned_SMT\n−9.8 mm vs. Unconstr.\n(p_Holm ≤ 0.0004, n=25)",
    xy=(50, 362.024), xytext=(41.5, 344.0),
    ha="center", fontsize=7.2, fontweight="bold", color="#27ae60",
)

ax.set_xlabel("Network Dropout Rate (%)")
ax.set_ylabel("Mean Seasonal Irrigation (mm, mean ± SE)")
ax.set_title("(b) Seasonal Irrigation Applied (n = 125 runs/point)", fontweight="bold")
ax.set_xticks([0, 25, 50])
ax.set_ylim(340, 390)
ax.legend(loc="upper left")

plt.tight_layout()
out6 = FIG_DIR / "fig6_unified_drainage_and_irrigation.png"
fig.savefig(out6, bbox_inches="tight")
plt.close(fig)
print("Saved:", out6)

# ---------------------------------------------------------------------------
# Figure 7: Safety_MAS Per-Rule Activation Counts (125 runs/dropout)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.6, 4.4))

x = np.arange(len(act))
width = 0.25

b1 = ax.bar(x - width, act["mean_rule1_rain"], width, label="Rule 1: Heavy Rain Block", color="#3498db", edgecolor="black", linewidth=0.5)
b2 = ax.bar(x, act["mean_rule2_sat"], width, label="Rule 2: Waterlogging Block", color="#e74c3c", edgecolor="black", linewidth=0.5)
b3 = ax.bar(x + width, act["mean_rule3_stale"], width, label="Rule 3: Stale-Telemetry Fallback", color="#27ae60", edgecolor="black", linewidth=0.5)

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.8,
                f"{h:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

ax.set_xticks(x)
ax.set_xticklabels([f"{int(d * 100)}%" for d in act["dropout_rate"]])
ax.set_xlabel("Network Dropout Rate (%)")
ax.set_ylabel("Mean Activations per Season (125 runs/dropout)")
ax.set_title("Safety_MAS Guardrail Activation Breakdown (Dry Season, 5 Seeds)", fontweight="bold")
ax.set_ylim(0, max(act["mean_rule3_stale"].max() * 1.18, 10))
ax.legend(loc="upper left")

plt.tight_layout()
out7 = FIG_DIR / "fig7_rule_activations.png"
fig.savefig(out7, bbox_inches="tight")
plt.close(fig)
print("Saved:", out7)