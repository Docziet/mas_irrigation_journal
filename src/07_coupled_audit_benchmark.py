"""
Stage 7: Peer-Review Audit & Ablation Benchmark
===============================================
Addresses four core reviewer critiques:
  1. Non-circular metrics from AquaCrop-OSPy's own water_flux output (deep drainage mm).
  2. Dropout-sensitive baseline (Tuned_SMT_Stale) that actually reads stale telemetry.
  3. Architecture & durability ablation: single-process dict vs. SQLite WAL
     (synchronous=OFF) vs. SQLite WAL (synchronous=FULL).
  4. Holm-Bonferroni corrected Wilcoxon signed-rank tests using 5 unique NASA POWER
     weather grid clusters (excluding duplicate Ado-Ekiti weather series).

Outputs:
  - results/audit_ablation_latency.csv
  - results/audit_dry_season_summary.csv
  - results/audit_holm_wilcoxon.csv
"""

import importlib.util
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import yaml

from aquacrop import AquaCropModel, Soil, Crop, InitialWaterContent, IrrigationManagement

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

Blackboard = mas_core.Blackboard
SoilMonitoringAgent = mas_core.SoilMonitoringAgent
WeatherPredictionAgent = mas_core.WeatherPredictionAgent
DecisionOrchestrationAgent = mas_core.DecisionOrchestrationAgent
ActuatorControlAgent = mas_core.ActuatorControlAgent
DeterministicSafetyShield = mas_core.DeterministicSafetyShield
prepare_weather = bench_rainy.prepare_weather
map_soil_type = bench_rainy.map_soil_type

# 5 independent NASA POWER weather clusters (Akure & Ado-Ekiti share one 0.5x0.5 deg cell)
UNIQUE_CLUSTER_SITES = ["Akure_Ondo", "Ibadan_Oyo", "Abeokuta_Ogun", "Osogbo_Osun", "Ikeja_Lagos"]


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return [round(float(x), 6) for x in adjusted]


def run_latency_ablation(n_steps: int = 500) -> pd.DataFrame:
    """Compare single-process in-memory dict vs 4-agent SQLite WAL (OFF vs FULL)."""
    rows = []

    # 1. Single-process in-memory dictionary baseline
    state = {}
    t0 = time.perf_counter_ns()
    for d in range(n_steps):
        state["soil"] = 0.45
        state["weather"] = 2.0
        proposed = 15.0 if state["soil"] < 0.45 else 0.0
        state["decision"] = 0.0 if state["weather"] >= 10.0 else proposed
        state["applied"] = state["decision"]
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    rows.append({"architecture": "SingleProcess_Dict", "sync_mode": "N/A", "steps": n_steps, "total_ms": round(elapsed_ms, 3), "mean_step_ms": round(elapsed_ms / n_steps, 4)})

    # 2. Four-agent SQLite WAL (synchronous=OFF) & (synchronous=FULL)
    for sync_mode in ["OFF", "FULL"]:
        db_path = ROOT / "data" / "processed" / f"ablation_{sync_mode.lower()}.db"
        bb = Blackboard(db_path)
        with bb._lock:
            bb._conn.execute(f"PRAGMA synchronous={sync_mode};")
            bb._conn.commit()
        bb.reset()
        sa = SoilMonitoringAgent(bb)
        wa = WeatherPredictionAgent(bb)
        da = DecisionOrchestrationAgent(bb, shield=DeterministicSafetyShield())
        aa = ActuatorControlAgent(bb)

        t0 = time.perf_counter_ns()
        for d in range(n_steps):
            sa.perceive_and_publish(d, 0.45, is_dropped=False)
            wa.perceive_and_publish(d, 2.0, is_dropped=False)
            da.decide(d, 15.0)
            aa.execute(d)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        bb.close()
        rows.append({"architecture": "FourAgent_SQLite_WAL", "sync_mode": sync_mode, "steps": n_steps, "total_ms": round(elapsed_ms, 3), "mean_step_ms": round(elapsed_ms / n_steps, 4)})

    return pd.DataFrame(rows)


def run_aquacrop_with_drainage(wdf: pd.DataFrame, start_year: int, soil_type: str, irr_depths: list[float]):
    end_year = start_year + 1
    season_w = wdf[(wdf["Date"] >= f"{start_year}-11-01") & (wdf["Date"] <= f"{end_year}-03-31")].copy()
    dates = season_w["Date"].iloc[: len(irr_depths)]
    sched = pd.DataFrame({"Date": dates, "Depth": irr_depths[: len(dates)]})

    model = AquaCropModel(
        sim_start_time=f"{start_year}/11/01",
        sim_end_time=f"{end_year}/03/31",
        weather_df=season_w,
        soil=Soil(soil_type=soil_type),
        crop=Crop("Maize", planting_date="11/01"),
        initial_water_content=InitialWaterContent(value=["FC"]),
        irrigation_management=IrrigationManagement(irrigation_method=3, Schedule=sched),
    )
    model.run_model(till_termination=True)
    res = model._outputs.final_stats
    yield_t = float(res["Dry yield (tonne/ha)"].iloc[0]) if (res is not None and not res.empty) else 0.0
    irr_mm = float(res["Seasonal irrigation (mm)"].iloc[0]) if (res is not None and not res.empty) else float(sum(irr_depths))

    wf = model._outputs.water_flux
    drain_mm = float(wf["DeepPerc"].sum()) if (wf is not None and "DeepPerc" in wf.columns) else np.nan
    return yield_t, irr_mm, drain_mm


def simulate_stale_baseline(controller: str, season_w: pd.DataFrame, dropout_rate: float, seed: int):
    """Dropout-sensitive controller: reads cached stale value directly when dropped."""
    rng = np.random.default_rng(seed)
    rain = season_w["Precipitation"].to_numpy()
    eto = season_w["ReferenceET"].to_numpy()
    sm = 0.65
    cached_sm = sm
    depths = []
    shield = DeterministicSafetyShield(rain_block_mm=10.0, sat_threshold=0.85, stale_max_mm=5.0)

    for d in range(len(season_w)):
        fc_rain = float(rain[d])
        dropped = bool(rng.random() < dropout_rate)
        if not dropped:
            cached_sm = sm

        if controller == "Tuned_SMT_Stale":
            # Uses stale cached reading directly during outages (no shield)
            applied = 12.0 if cached_sm < 0.50 else 0.0
        elif controller == "Safety_MAS":
            proposed = 15.0 if cached_sm < 0.45 else (8.0 if (cached_sm < 0.55 and fc_rain < 5.0) else 0.0)
            soil_rec = {"value": {"moisture_frac": cached_sm}, "is_stale": dropped}
            weather_rec = {"value": {"forecast_rain_mm": fc_rain}, "is_stale": dropped}
            applied, _, _ = shield.filter_action(proposed, soil_rec, weather_rec)
        else:
            applied = 0.0

        depths.append(applied)
        sm = float(np.clip(sm + (rain[d] + applied - eto[d]) / 120.0, 0.15, 0.98))

    return depths


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    soil_df = pd.read_csv(SOIL_CSV).set_index("site")

    print("=" * 74)
    print("STAGE 7: PEER-REVIEW AUDIT (NON-CIRCULAR DRAINAGE, ABLATION & HOLM TESTS)")
    print("=" * 74)

    # Part A: Architecture & durability ablation
    ab_df = run_latency_ablation(n_steps=500)
    ab_df.to_csv(RES_DIR / "audit_ablation_latency.csv", index=False)
    print("\n--- Architecture & Durability Ablation (500 simulated days) ---")
    print(ab_df.to_string(index=False))

    # Part B: Non-circular AquaCrop drainage comparison (5 unique weather clusters)
    rows = []
    start_years = [2019, 2020, 2021, 2022, 2023]
    dropouts = [0.0, 0.25, 0.50]

    for site in UNIQUE_CLUSTER_SITES:
        coords = cfg["sites"][site]
        soil_type = map_soil_type(float(soil_df.loc[site, "sand_representative"]), float(soil_df.loc[site, "clay_representative"]))
        wdf = prepare_weather(site, coords["lat"])
        for sy in start_years:
            season_w = wdf[(wdf["Date"] >= f"{sy}-11-01") & (wdf["Date"] <= f"{sy+1}-03-31")].copy()
            for dr in dropouts:
                for ctrl in ["Tuned_SMT_Stale", "Safety_MAS"]:
                    seed = hash(("audit", site, sy, dr)) % (2**31 - 1)
                    depths = simulate_stale_baseline(ctrl, season_w, dr, seed)
                    y, irr, drain = run_aquacrop_with_drainage(wdf, sy, soil_type, depths)
                    rows.append({
                        "site": site,
                        "season": f"{sy}/{sy+1}",
                        "dropout_rate": dr,
                        "controller": ctrl,
                        "yield_t_ha": round(y, 4),
                        "irrigation_mm": round(irr, 2),
                        "aquacrop_deep_perc_mm": round(drain, 2) if np.isfinite(drain) else np.nan,
                    })

    raw = pd.DataFrame(rows)
    summary = raw.groupby(["dropout_rate", "controller"], as_index=False).agg(
        mean_yield_t_ha=("yield_t_ha", "mean"),
        mean_irr_mm=("irrigation_mm", "mean"),
        mean_deep_perc_mm=("aquacrop_deep_perc_mm", "mean"),
    ).round(3)
    summary.to_csv(RES_DIR / "audit_dry_season_summary.csv", index=False)

    print("\n--- Non-Circular Dry-Season Summary (5 Independent Weather Clusters) ---")
    print(summary.to_string(index=False))

    # Part C: Holm-Bonferroni corrected Wilcoxon tests
    stat_rows = []
    p_raw = []
    for dr in dropouts:
        sub = raw[raw["dropout_rate"] == dr]
        mas = sub[sub["controller"] == "Safety_MAS"].sort_values(["site", "season"])
        smt = sub[sub["controller"] == "Tuned_SMT_Stale"].sort_values(["site", "season"])
        for metric in ["yield_t_ha", "irrigation_mm", "aquacrop_deep_perc_mm"]:
            diff = mas[metric].to_numpy() - smt[metric].to_numpy()
            p_val = 1.0 if np.all(np.isnan(diff)) or np.all(diff == 0) else float(wilcoxon(mas[metric], smt[metric]).pvalue)
            p_raw.append(p_val)
            stat_rows.append({
                "dropout_rate": dr,
                "metric": metric,
                "mas_mean": round(float(mas[metric].mean()), 3),
                "smt_stale_mean": round(float(smt[metric].mean()), 3),
                "wilcoxon_p_raw": round(p_val, 6),
            })

    holm = holm_bonferroni(p_raw)
    for row, adj in zip(stat_rows, holm):
        row["wilcoxon_p_holm"] = adj

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(RES_DIR / "audit_holm_wilcoxon.csv", index=False)

    print("\n--- Holm-Bonferroni Corrected Wilcoxon Tests (5 Independent Clusters) ---")
    print(stat_df.to_string(index=False))


if __name__ == "__main__":
    main()