"""
Stage 9: Shield Isolation Ablation (Unconstrained_Stale) & Crash-Recovery Test
==============================================================================
1. Compares Unconstrained_Stale (same policy as Safety_MAS on stale telemetry,
   NO safety shield) vs. Safety_MAS vs. Tuned_SMT_Stale across 5 independent
   NASA POWER weather clusters using AquaCrop-OSPy's own DeepPerc (mm).
2. Runs an actual subprocess crash-recovery test (abrupt termination mid-run)
   comparing SQLite WAL synchronous=OFF vs. synchronous=FULL durability.

Outputs:
  - results/stage9_shield_ablation_summary.csv
  - results/stage9_shield_ablation_wilcoxon.csv
  - results/stage9_crash_recovery.csv
"""

import importlib.util
import os
import subprocess
import sys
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


def simulate_controller_stale(controller: str, season_w: pd.DataFrame, dropout_rate: float, seed: int):
    rng = np.random.default_rng(seed)
    rain = season_w["Precipitation"].to_numpy()
    eto = season_w["ReferenceET"].to_numpy()
    sm = 0.65
    cached_sm = sm
    cached_rain = float(rain[0])
    depths = []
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
            # Identical policy to Safety_MAS on stale telemetry, NO safety shield
            applied = proposed
        elif controller == "Safety_MAS":
            soil_rec = {"value": {"moisture_frac": cached_sm}, "is_stale": dropped}
            weather_rec = {"value": {"forecast_rain_mm": cached_rain}, "is_stale": dropped}
            applied, _, _ = shield.filter_action(proposed, soil_rec, weather_rec)
        else:
            applied = 0.0

        depths.append(applied)
        sm = float(np.clip(sm + (rain[d] + applied - eto[d]) / 120.0, 0.15, 0.98))

    return depths


def run_crash_recovery_test(n_writes: int = 100) -> pd.DataFrame:
    """Abruptly kills a child process mid-run with os._exit(1) and verifies surviving rows."""
    rows = []
    child_code = """
import sqlite3, os, sys
db_path, sync_mode, n_writes = sys.argv[1], sys.argv[2], int(sys.argv[3])
conn = sqlite3.connect(db_path)
conn.execute("PRAGMA journal_mode=WAL;")
conn.execute(f"PRAGMA synchronous={sync_mode};")
conn.execute("CREATE TABLE IF NOT EXISTS audit_log (id INTEGER PRIMARY KEY, sim_day INT, decision REAL)")
conn.execute("DELETE FROM audit_log")
conn.commit()
for i in range(n_writes):
    conn.execute("INSERT INTO audit_log (sim_day, decision) VALUES (?, ?)", (i, 12.0))
    conn.commit()
    if i == n_writes // 2:
        os._exit(1)  # Simulated abrupt power loss / process kill mid-run
"""
    for sync_mode in ["OFF", "FULL"]:
        db_path = ROOT / "data" / "processed" / f"crash_test_{sync_mode.lower()}.db"
        if db_path.exists():
            db_path.unlink()
        for ext in ["-wal", "-shm"]:
            p = Path(str(db_path) + ext)
            if p.exists():
                p.unlink()

        proc = subprocess.run([sys.executable, "-c", child_code, str(db_path), sync_mode, str(n_writes)], check=False)

        import sqlite3
        conn = sqlite3.connect(str(db_path))
        surviving = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
        conn.close()

        expected_at_kill = (n_writes // 2) + 1
        rows.append({
            "sync_mode": sync_mode,
            "exit_code": proc.returncode,
            "expected_committed": expected_at_kill,
            "surviving_rows": surviving,
            "lost_rows": max(0, expected_at_kill - surviving),
            "integrity_check": integrity,
        })

    return pd.DataFrame(rows)


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    soil_df = pd.read_csv(SOIL_CSV).set_index("site")

    print("=" * 76)
    print("STAGE 9: SHIELD ISOLATION ABLATION (Unconstrained_Stale) & CRASH-RECOVERY")
    print("=" * 76)

    # 1. Crash-recovery test
    crash_df = run_crash_recovery_test(n_writes=100)
    crash_df.to_csv(RES_DIR / "stage9_crash_recovery.csv", index=False)
    print("\n--- Subprocess Crash-Recovery Test (Abrupt Kill at Write #51) ---")
    print(crash_df.to_string(index=False))

    # 2. Shield isolation ablation on 5 independent weather clusters
    rows = []
    start_years = [2019, 2020, 2021, 2022, 2023]
    dropouts = [0.0, 0.25, 0.50]
    controllers = ["Tuned_SMT_Stale", "Unconstrained_Stale", "Safety_MAS"]

    for site in UNIQUE_CLUSTER_SITES:
        coords = cfg["sites"][site]
        soil_type = map_soil_type(float(soil_df.loc[site, "sand_representative"]), float(soil_df.loc[site, "clay_representative"]))
        wdf = prepare_weather(site, coords["lat"])
        for sy in start_years:
            season_w = wdf[(wdf["Date"] >= f"{sy}-11-01") & (wdf["Date"] <= f"{sy+1}-03-31")].copy()
            for dr in dropouts:
                for ctrl in controllers:
                    seed = hash(("s9", site, sy, dr)) % (2**31 - 1)
                    depths = simulate_controller_stale(ctrl, season_w, dr, seed)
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
    summary.to_csv(RES_DIR / "stage9_shield_ablation_summary.csv", index=False)

    print("\n--- Shield Isolation Summary (5 Independent Weather Clusters) ---")
    print(summary.to_string(index=False))

    # 3. Holm-Bonferroni Wilcoxon tests: Safety_MAS vs Unconstrained_Stale
    stat_rows = []
    p_raw = []
    for dr in dropouts:
        sub = raw[raw["dropout_rate"] == dr]
        mas = sub[sub["controller"] == "Safety_MAS"].sort_values(["site", "season"])
        unc = sub[sub["controller"] == "Unconstrained_Stale"].sort_values(["site", "season"])
        for metric in ["yield_t_ha", "irrigation_mm", "aquacrop_deep_perc_mm"]:
            diff = mas[metric].to_numpy() - unc[metric].to_numpy()
            p_val = 1.0 if np.all(np.isnan(diff)) or np.all(diff == 0) else float(wilcoxon(mas[metric], unc[metric]).pvalue)
            p_raw.append(p_val)
            stat_rows.append({
                "dropout_rate": dr,
                "metric": metric,
                "mas_mean": round(float(mas[metric].mean()), 3),
                "unconstrained_stale_mean": round(float(unc[metric].mean()), 3),
                "wilcoxon_p_raw": round(p_val, 6),
            })

    holm = holm_bonferroni(p_raw)
    for row, adj in zip(stat_rows, holm):
        row["wilcoxon_p_holm"] = adj

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(RES_DIR / "stage9_shield_ablation_wilcoxon.csv", index=False)

    print("\n--- Holm-Bonferroni Wilcoxon: Safety_MAS vs Unconstrained_Stale (n=25) ---")
    print(stat_df.to_string(index=False))


if __name__ == "__main__":
    main()