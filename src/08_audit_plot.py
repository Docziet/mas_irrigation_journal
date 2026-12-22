"""
Stage 8: Generate Figure 6 for Section 4.4 (Peer-Review Audit)
Visualizes Table 5 (Architecture Latency Ablation) and
Table 6 (Non-Circular AquaCrop-OSPy Deep Percolation vs. Dropout).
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

ab_df = pd.read_csv(RES_DIR / "audit_ablation_latency.csv")
dry_df = pd.read_csv(RES_DIR / "audit_dry_season_summary.csv")

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

# Panel A: Non-circular AquaCrop Deep Percolation vs Dropout
ax = axes[0]
for ctrl, color, marker, label in [
    ("Tuned_SMT_Stale", "#e67e22", "s", "Tuned_SMT_Stale (No Shield)"),
    ("Safety_MAS", "#27ae60", "o", "Safety_MAS (Proposed)"),
]:
    sub = dry_df[dry_df["controller"] == ctrl].sort_values("dropout_rate")
    ax.plot(
        sub["dropout_rate"] * 100,
        sub["mean_deep_perc_mm"],
        marker=marker, color=color, linewidth=2.2, markersize=6.5, label=label,
    )

ax.annotate("-11.4%\n(p_Holm=0.026)", xy=(25, 57.234), xytext=(25, 50.5),
            ha="center", fontsize=7.8, fontweight="bold", color="#27ae60")
ax.annotate("-22.1%\n(p_Holm=0.0005)", xy=(50, 57.222), xytext=(46, 50.5),
            ha="center", fontsize=7.8, fontweight="bold", color="#27ae60")

ax.set_xlabel("Network Dropout Rate (%)")
ax.set_ylabel("AquaCrop Deep Percolation (mm)")
ax.set_title("(a) Subsurface Drainage Waste vs. Outage Rate", fontweight="bold")
ax.set_xticks([0, 25, 50])
ax.set_ylim(45, 80)
ax.legend(loc="upper left")

# Panel B: Log-scale Step Latency Ablation
ax = axes[1]
labels = [
    "SingleProcess\n(Dict)",
    "4-Agent SQLite\nWAL (sync=OFF)",
    "4-Agent SQLite\nWAL (sync=FULL)",
]
vals = ab_df["mean_step_ms"].to_numpy()
colors = ["#95a5a6", "#3498db", "#2c3e50"]
bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.5)
ax.set_yscale("log")
ax.set_ylabel("Mean Step Latency (ms, log scale)")
ax.set_title("(b) Architecture & Durability Latency Ablation", fontweight="bold")
ax.set_ylim(1e-4, 1e2)

for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.4, f"{v:.4f} ms",
            ha="center", va="bottom", fontsize=8, fontweight="bold")

plt.tight_layout()
out_path = FIG_DIR / "fig6_audit_drainage_and_ablation.png"
fig.savefig(out_path, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_path)