"""
Stage 10: Generate Figure 7 for Section 4.5 (Shield Isolation Ablation)
Visualizes Table 9 (Safety_MAS vs. Unconstrained_Stale vs. Tuned_SMT_Stale)
across 0%, 25%, and 50% network dropout rates.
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

df = pd.read_csv(RES_DIR / "stage9_shield_ablation_summary.csv")

fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))

styles = [
    ("Tuned_SMT_Stale", "#e67e22", "s", "Tuned_SMT_Stale (No Shield)"),
    ("Unconstrained_Stale", "#8e44ad", "^", "Unconstrained_Stale (No Shield)"),
    ("Safety_MAS", "#27ae60", "o", "Safety_MAS (With Shield)"),
]

# Panel (a): Deep Percolation
ax = axes[0]
for ctrl, color, marker, label in styles:
    sub = df[df["controller"] == ctrl].sort_values("dropout_rate")
    ax.plot(
        sub["dropout_rate"] * 100,
        sub["mean_deep_perc_mm"],
        marker=marker, color=color, linewidth=2.2, markersize=6.5, label=label,
    )

ax.annotate("-6.0% vs. Unconstrained\n(p_Holm=0.00064)", xy=(25, 56.696), xytext=(25, 50.8),
            ha="center", fontsize=7.6, fontweight="bold", color="#27ae60")
ax.annotate("-17.9% vs. Unconstrained\n(p_Holm=0.00028)", xy=(50, 56.420), xytext=(45, 50.8),
            ha="center", fontsize=7.6, fontweight="bold", color="#27ae60")

ax.set_xlabel("Network Dropout Rate (%)")
ax.set_ylabel("AquaCrop Deep Percolation (mm)")
ax.set_title("(a) Shield Isolation: Deep Percolation Waste", fontweight="bold")
ax.set_xticks([0, 25, 50])
ax.set_ylim(48, 80)
ax.legend(loc="upper left")

# Panel (b): Seasonal Irrigation Applied
ax = axes[1]
for ctrl, color, marker, label in styles:
    sub = df[df["controller"] == ctrl].sort_values("dropout_rate")
    ax.plot(
        sub["dropout_rate"] * 100,
        sub["mean_irr_mm"],
        marker=marker, color=color, linewidth=2.2, markersize=6.5, label=label,
    )

ax.annotate("-11.68 mm (-3.1%)\n(p_Holm=0.00016)", xy=(50, 361.16), xytext=(44, 355.5),
            ha="center", fontsize=7.6, fontweight="bold", color="#27ae60")

ax.set_xlabel("Network Dropout Rate (%)")
ax.set_ylabel("Mean Seasonal Irrigation (mm)")
ax.set_title("(b) Shield Isolation: Seasonal Irrigation", fontweight="bold")
ax.set_xticks([0, 25, 50])
ax.set_ylim(353, 377)
ax.legend(loc="upper left")

plt.tight_layout()
out_path = FIG_DIR / "fig7_shield_isolation_ablation.png"
fig.savefig(out_path, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_path)