"""
Stage 14: Generate Figure for Hargreaves–Samani vs. FAO-56 Penman–Monteith ETo
==============================================================================
Output: results/figures/fig_eto_hg_vs_pm.png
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

df = pd.read_csv(RES_DIR / "stage13_eto_comparison.csv")
labels = [s.replace("_", "\n") for s in df["site"]]
x = np.arange(len(df))
width = 0.36

fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))

# Panel (a): Mean Daily ETo (HG vs. PM)
ax_a = axes[0]
b1 = ax_a.bar(
    x - width / 2, df["mean_ETo_HG_mm_day"], width,
    label="Hargreaves–Samani (HG)", color="#e67e22", edgecolor="black", linewidth=0.5,
)
b2 = ax_a.bar(
    x + width / 2, df["mean_ETo_PM_mm_day"], width,
    label="FAO-56 Penman–Monteith (PM)", color="#2980b9", edgecolor="black", linewidth=0.5,
)

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax_a.text(
            bar.get_x() + bar.get_width() / 2, h + 0.06,
            f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
        )

ax_a.set_xticks(x)
ax_a.set_xticklabels(labels)
ax_a.set_ylabel("Mean Daily ETo (mm/day)")
ax_a.set_title("(a) Mean Daily ETo: HG vs. PM (2015–2024)", fontweight="bold")
ax_a.set_ylim(0, 5.25)  # Plenty of headroom for 4.08 below the legend
ax_a.legend(loc="upper right")

# Panel (b): Bias (HG - PM) with RMSE & r annotations
ax_b = axes[1]
colors = ["#27ae60" if b >= 0 else "#c0392b" for b in df["bias_HG_minus_PM"]]
bars_b = ax_b.bar(x, df["bias_HG_minus_PM"], width=0.55, color=colors, edgecolor="black", linewidth=0.5)
ax_b.axhline(0, color="black", linewidth=0.9)
mean_bias = df["bias_HG_minus_PM"].mean()
ax_b.axhline(mean_bias, color="#555555", linestyle="--", linewidth=1.2,
             label=f"Overall Mean Bias ({mean_bias:+.3f} mm/day)")

for bar, row in zip(bars_b, df.itertuples()):
    h = bar.get_height()
    va = "bottom" if h >= 0 else "top"
    offset = 0.03 if h >= 0 else -0.03
    ax_b.text(
        bar.get_x() + bar.get_width() / 2, h + offset,
        f"{h:+.3f}\n(RMSE={row.rmse_mm_day:.2f},\nr={row.pearson_r:.2f})",
        ha="center", va=va, fontsize=6.9, fontweight="bold",
    )

ax_b.set_xticks(x)
ax_b.set_xticklabels(labels)
ax_b.set_ylabel("Bias: HG − PM (mm/day)")
ax_b.set_title("(b) Daily ETo Bias, RMSE & Correlation", fontweight="bold")
ax_b.set_ylim(-1.0, 1.0)  # Shows both positive inland bars and negative Ikeja bar
ax_b.legend(loc="lower left", fontsize=8)

plt.tight_layout()
out_path = FIG_DIR / "fig_eto_hg_vs_pm.png"
fig.savefig(out_path, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_path)