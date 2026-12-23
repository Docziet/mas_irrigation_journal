"""
Stage 11: Unified Multi-Seed Audit & Rule-Activation Benchmark
==============================================================
Replaces the separate single-seed Stage 7 and Stage 9 drainage runs with ONE
reproducible multi-seed dataset (fixed seeds 0..4, no Python hash()) so all
tables in the manuscript agree exactly.

Also logs:
  - Per-rule activation counts for Rules 1, 2, and 3
  - Both n=25 cluster-year AND n=5 cluster-mean Wilcoxon tests
  - Holm-Bonferroni correction applied within each 9-test comparison family

Outputs:
  - results/stage11_unified_summary.csv
  - results/stage11_rule_activations.csv
  - results/stage11_wilcoxon_n25.csv
  - results/stage11_wilcoxon_n5_clusters.csv
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "settings.yaml"
SOIL_CSV = ROOT / "data" / "processed" / "soil_all_sites.csv"
RES_DIR = ROOT / "results"

spec_mas = importlib.util.spec_from_file_location("mas_core", ROOT / "src" / "03_blackboard_mas.py")
mas_core = importlib.util.module_from_spec(spec_mas)
spec_mas.loader.exec_module(mas_core)

spec_b4 = importlib.util.spec_from_file_location("bench_rainy", ROOT / "src" / "04_run_benchmarks.py")
bench_rainy = importlib.util.module_from_spec(spec_b4)
spec_b4.loader.exec_module(bench_rainy)

spec_b7 = importlib.util.spec_from_file_location("audit7", ROOT / "src" / "07_coupled_audit_benchmark.py")
audit7 = importlib.util.module_from_spec(spec_b7)
spec_b7.loader.exec_module(audit7)

DeterministicSafetyShield = mas_core.DeterministicSafetyShield
prepare_weather = bench_rainy.prepare_weather
map_soil_type = bench_rainy.map_soil_type
run_aquacrop_with_drainage = audit7.run_aquacrop_with_drainage
holm_bonferroni = audit7.holm_bonferroni
UNIQUE_CLUSTER_SITES = audit7.UNIQUE_CLUSTER_SITES

SEEDS = [0, 1, 2, 3, 4]
START_YEARS = [2019, 2020, 2021, 2022, 2023]
DROPOUTS = [0.0, 0.25, 0.50]
CONTROLLERS = ["Tuned_SMT_Stale", "Unconstrained_Stale", "Safety_MAS"]


def simulate_with_rule_counts(controller: str, season_w: pd.DataFrame, dropout_rate: float, seed: int):
    rng = np.random.default_rng(seed)
    rain = season_w["Precipitation"].to_numpy()
    eto = season_w["ReferenceET"].to_numpy()
    sm = 0.65
    cached_sm = sm
    cached_rain = float(rain[0])
    depths = []
    counts = {"rule1_rain": 0, "rule2_sat": 0, "rule3_stale": 0}
    shield = DeterministicSafetyShield(rain_block_mm=10.0, sat_threshold=0.85, stale_max_mm=5.0)

    for d in range(len(season_w)):
        fc_rain = float(rain[d])
        dropped = bool(rng.random() < dropout_rate)
        if not dropped:
            cached_sm = sm
            cached_rain = fc_rain

        proposed = 15.0 if cached_sm < 0.45 else (8.0 if (cached_sm < 0.55 and cached_rain < 5.0) else 0.0)

        if controller == "Tuned_SMT_Stale":
            applied = 12.0 if cached_sm < 0.50 else 0.0
        elif controller == "Unconstrained_Stale":
            applied = proposed
        elif controller == "Safety_MAS":
            soil_rec = {"value": {"moisture_frac": cached_sm}, "is_stale": dropped}
            weather_rec = {"value": {"forecast_rain_mm": cached_rain}, "is_stale": dropped}
            applied, triggered, reason = shield.filter_action(proposed, soil_rec, weather_rec)
            if triggered:
                r = str(reason).upper()
                if "RAIN" in r:
                    counts["rule1_rain"] += 1
                elif "WATERLOG" in r or "SAT" in r:
                    counts["rule2_sat"] += 1
                elif "STALE" in r:
                    counts["rule3_stale"] += 1
        else:
            applied = 0.0

        depths.append(applied)
        sm = float(np.clip(sm + (rain[d] + applied - eto[d]) / 120.0, 0.15, 0.98))

    return depths, counts


def run_wilcoxon_family(df: pd.DataFrame, baseline: str, group_cols: list[str]) -> pd.DataFrame:
    rows, p_raw = [], []
    for dr in DROPOUTS:
        sub = df[df["dropout_rate"] == dr]
        mas = sub[sub["controller"] == "Safety_MAS"].sort_values(group_cols)
        base = sub[sub["controller"] == baseline].sort_values(group_cols)
        for metric in ["yield_t_ha", "irrigation_mm", "aquacrop_deep_perc_mm"]:
            diff = mas[metric].to_numpy() - base[metric].to_numpy()
            if np.all(np.isnan(diff)) or np.all(diff == 0):
                p_val = 1.0
            else:
                p_val = float(wilcoxon(mas[metric], base[metric]).pvalue)
            p_raw.append(p_val)
            rows.append({
                "comparison": f"Safety_MAS_vs_{baseline}",
                "n_pairs": len(mas),
                "dropout_rate": dr,
                "metric": metric,
                "mas_mean": round(float(mas[metric].mean()), 3),
                "base_mean": round(float(base[metric].mean()), 3),
                "wilcoxon_p_raw": round(p_val, 6),
            })

    holm = holm_bonferroni(p_raw)
    for r, adj in zip(rows, holm):
        r["wilcoxon_p_holm"] = adj
    return pd.DataFrame(rows)


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    soil_df = pd.read_csv(SOIL_CSV).set_index("site")

    print("=" * 78)
    print("STAGE 11: UNIFIED MULTI-SEED AUDIT (5 SEEDS x 5 CLUSTERS x 5 SEASONS)")
    print("=" * 78)

    all_rows = []
    for site_idx, site in enumerate(UNIQUE_CLUSTER_SITES):
        coords = cfg["sites"][site]
        soil_type = map_soil_type(
            float(soil_df.loc[site, "sand_representative"]),
            float(soil_df.loc[site, "clay_representative"]),
        )
        wdf = prepare_weather(site, coords["lat"])
        for sy in START_YEARS:
            season_w = wdf[(wdf["Date"] >= f"{sy}-11-01") & (wdf["Date"] <= f"{sy+1}-03-31")].copy()
            for dr_idx, dr in enumerate(DROPOUTS):
                for s in SEEDS:
                    # Fully deterministic seed independent of Python hash randomization
                    det_seed = 100000 * s + 1000 * site_idx + 10 * (sy - 2019) + dr_idx
                    for ctrl in CONTROLLERS:
                        depths, counts = simulate_with_rule_counts(ctrl, season_w, dr, det_seed)
                        y, irr, drain = run_aquacrop_with_drainage(wdf, sy, soil_type, depths)
                        all_rows.append({
                            "seed": s,
                            "site": site,
                            "season": f"{sy}/{sy+1}",
                            "dropout_rate": dr,
                            "controller": ctrl,
                            "yield_t_ha": y,
                            "irrigation_mm": irr,
                            "aquacrop_deep_perc_mm": drain,
                            **counts,
                        })

    raw = pd.DataFrame(all_rows)

    # 1. Unified Summary (mean ± SD across all 125 runs per dropout/controller)
    summary = raw.groupby(["dropout_rate", "controller"], as_index=False).agg(
        n_runs=("yield_t_ha", "count"),
        mean_yield=("yield_t_ha", "mean"),
        sd_yield=("yield_t_ha", "std"),
        mean_irr=("irrigation_mm", "mean"),
        sd_irr=("irrigation_mm", "std"),
        mean_deep_perc=("aquacrop_deep_perc_mm", "mean"),
        sd_deep_perc=("aquacrop_deep_perc_mm", "std"),
    ).round(3)
    summary.to_csv(RES_DIR / "stage11_unified_summary.csv", index=False)
    print("\n--- Unified Multi-Seed Summary (mean ± SD, n=125 runs/row) ---")
    print(summary.to_string(index=False))

    # 2. Rule activation counts for Safety_MAS
    act = raw[raw["controller"] == "Safety_MAS"].groupby("dropout_rate", as_index=False).agg(
        mean_rule1_rain=("rule1_rain", "mean"),
        mean_rule2_sat=("rule2_sat", "mean"),
        mean_rule3_stale=("rule3_stale", "mean"),
        total_rule1=("rule1_rain", "sum"),
        total_rule2=("rule2_sat", "sum"),
        total_rule3=("rule3_stale", "sum"),
    ).round(3)
    act.to_csv(RES_DIR / "stage11_rule_activations.csv", index=False)
    print("\n--- Safety_MAS Rule Activation Counts (125 runs/dropout) ---")
    print(act.to_string(index=False))

    # 3. Cluster-year level (n=25, averaged over the 5 seeds)
    cy = raw.groupby(["site", "season", "dropout_rate", "controller"], as_index=False)[
        ["yield_t_ha", "irrigation_mm", "aquacrop_deep_perc_mm"]
    ].mean()
    w25 = pd.concat([
        run_wilcoxon_family(cy, "Tuned_SMT_Stale", ["site", "season"]),
        run_wilcoxon_family(cy, "Unconstrained_Stale", ["site", "season"]),
    ], ignore_index=True)
    w25.to_csv(RES_DIR / "stage11_wilcoxon_n25.csv", index=False)
    print("\n--- Holm-Bonferroni Wilcoxon (n=25 cluster-year pairs, seed-averaged) ---")
    print(w25.to_string(index=False))

    # 4. Cluster-mean sensitivity test (n=5 independent weather clusters)
    cl = raw.groupby(["site", "dropout_rate", "controller"], as_index=False)[
        ["yield_t_ha", "irrigation_mm", "aquacrop_deep_perc_mm"]
    ].mean()
    w5 = pd.concat([
        run_wilcoxon_family(cl, "Tuned_SMT_Stale", ["site"]),
        run_wilcoxon_family(cl, "Unconstrained_Stale", ["site"]),
    ], ignore_index=True)
    w5.to_csv(RES_DIR / "stage11_wilcoxon_n5_clusters.csv", index=False)
    print("\n--- Cluster-Mean Sensitivity Test (n=5 independent weather clusters) ---")
    print(w5.to_string(index=False))


if __name__ == "__main__":
    main()