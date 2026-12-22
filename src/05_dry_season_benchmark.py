"""
Stage 5: Dry-Season Stress Test (Nov-Mar) — AquaCrop-OSPy + Fault Injection
===========================================================================
Complements Stage 4 (Rainy Season: Apr-Sep) by evaluating all 5 controllers
under genuine water scarcity across 6 Southwestern Nigeria sites:
  - 5 dry seasons: Nov 1 -> Mar 31 (2019/20 through 2023/24)
  - 4 network dropout rates: 0%, 10%, 25%, 50%

Outputs:
  - results/dry_benchmark_raw_runs.csv
  - results/dry_benchmark_summary.csv
  - results/dry_statistical_tests.csv
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import yaml

from aquacrop import AquaCropModel, Soil, Crop, InitialWaterContent, IrrigationManagement

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "settings.yaml"
SOIL_CSV = ROOT / "data" / "processed" / "soil_all_sites.csv"
RAW_DIR = ROOT / "data" / "raw"
RES_DIR = ROOT / "results"

# Reuse Stage 3 MAS classes & Stage 4 helpers cleanly
spec_mas = importlib.util.spec_from_file_location("mas_core", ROOT / "src" / "03_blackboard_mas.py")
mas_core = importlib.util.module_from_spec(spec_mas)
spec_mas.loader.exec_module(mas_core)

spec_b4 = importlib.util.spec_from_file_location("bench_rainy", ROOT / "src" / "04_run_benchmarks.py")
bench_rainy = importlib.util.module_from_spec(spec_b4)
spec_b4.loader.exec_module(bench_rainy)

Blackboard = mas_core.Blackboard
prepare_weather = bench_rainy.prepare_weather
map_soil_type = bench_rainy.map_soil_type
simulate_controller = bench_rainy.simulate_controller


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_aquacrop_dry_season(
    wdf: pd.DataFrame,
    start_year: int,
    soil_type: str,
    irr_depths: list[float] | None = None,
):
    end_year = start_year + 1
    start_str = f"{start_year}/11/01"
    end_str = f"{end_year}/03/31"
    season_w = wdf[
        (wdf["Date"] >= f"{start_year}-11-01") & (wdf["Date"] <= f"{end_year}-03-31")
    ].copy()

    if irr_depths is None:
        irr_mgmt = IrrigationManagement(irrigation_method=0)  # Rainfed
    else:
        dates = season_w["Date"].iloc[: len(irr_depths)]
        sched = pd.DataFrame({"Date": dates, "Depth": irr_depths[: len(dates)]})
        irr_mgmt = IrrigationManagement(irrigation_method=3, Schedule=sched)

    model = AquaCropModel(
        sim_start_time=start_str,
        sim_end_time=end_str,
        weather_df=season_w,
        soil=Soil(soil_type=soil_type),
        crop=Crop("Maize", planting_date="11/01"),
        initial_water_content=InitialWaterContent(value=["FC"]),
        irrigation_management=irr_mgmt,
    )
    model.run_model(till_termination=True)
    res = model._outputs.final_stats
    if res is None or res.empty:
        cg = model._outputs.crop_growth
        yield_t_ha = float(cg["dry_yield"].iloc[-1]) if (cg is not None and not cg.empty) else 0.0
        irr_mm = float(sum(irr_depths)) if irr_depths else 0.0
    else:
        yield_t_ha = float(res["Dry yield (tonne/ha)"].iloc[0])
        irr_mm = float(res["Seasonal irrigation (mm)"].iloc[0])
    return yield_t_ha, irr_mm


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    soil_df = pd.read_csv(SOIL_CSV).set_index("site")

    start_years = [2019, 2020, 2021, 2022, 2023]
    dropouts = [0.0, 0.10, 0.25, 0.50]
    controllers = ["Rainfed", "Fixed_Interval", "Tuned_SMT", "Unconstrained_Policy", "Safety_MAS"]

    bb = Blackboard(ROOT / "data" / "processed" / "blackboard_dry.db")
    records = []

    print("=" * 78, flush=True)
    print("STAGE 5: DRY-SEASON STRESS TEST (NOV 1 - MAR 31)", flush=True)
    print("=" * 78, flush=True)

    for site, coords in cfg["sites"].items():
        sand = float(soil_df.loc[site, "sand_representative"])
        clay = float(soil_df.loc[site, "clay_representative"])
        soil_type = map_soil_type(sand, clay)
        wdf = prepare_weather(site, coords["lat"])
        print(f"\n[{site}] soil={soil_type} (sand={sand:.1f}%, clay={clay:.1f}%)", flush=True)

        for sy in start_years:
            ey = sy + 1
            print(f"  -> running dry season {sy}/{ey}...", flush=True)
            season_w = wdf[
                (wdf["Date"] >= f"{sy}-11-01") & (wdf["Date"] <= f"{ey}-03-31")
            ].copy()
            rf_yield, _ = run_aquacrop_dry_season(wdf, sy, soil_type, irr_depths=None)

            for dr in dropouts:
                for ctrl in controllers:
                    if ctrl == "Rainfed":
                        y, irr, viol, lat_ms = rf_yield, 0.0, 0, 0.0
                    else:
                        seed = hash(("dry", site, sy, dr, ctrl)) % (2**31 - 1)
                        depths, viol, lat_ms = simulate_controller(ctrl, season_w, dr, seed, bb)
                        y, irr = run_aquacrop_dry_season(wdf, sy, soil_type, irr_depths=depths)

                    wue = (y * 1000.0) / irr if irr > 0 else np.nan
                    yield_vs_rf = (y / rf_yield * 100.0) if rf_yield > 0 else np.nan

                    records.append({
                        "season": f"{sy}/{ey}",
                        "site": site,
                        "soil_type": soil_type,
                        "dropout_rate": dr,
                        "controller": ctrl,
                        "yield_t_ha": round(y, 4),
                        "irrigation_mm": round(irr, 2),
                        "wue_kg_ha_mm": round(wue, 2) if np.isfinite(wue) else np.nan,
                        "yield_vs_rainfed_pct": round(yield_vs_rf, 2) if np.isfinite(yield_vs_rf) else np.nan,
                        "safety_violations": int(viol),
                        "mean_latency_ms": round(lat_ms, 4),
                    })

        print(f"  completed {len(start_years) * len(dropouts) * len(controllers)} runs", flush=True)

    bb.close()

    raw_df = pd.DataFrame(records)
    raw_df.to_csv(RES_DIR / "dry_benchmark_raw_runs.csv", index=False)

    summary = (
        raw_df.groupby(["dropout_rate", "controller"], as_index=False)
        .agg(
            mean_yield_t_ha=("yield_t_ha", "mean"),
            std_yield_t_ha=("yield_t_ha", "std"),
            mean_irr_mm=("irrigation_mm", "mean"),
            mean_wue=("wue_kg_ha_mm", "mean"),
            mean_violations=("safety_violations", "mean"),
            mean_latency_ms=("mean_latency_ms", "mean"),
        )
        .round(3)
    )
    summary.to_csv(RES_DIR / "dry_benchmark_summary.csv", index=False)

    stat_rows = []
    for dr in dropouts:
        sub = raw_df[raw_df["dropout_rate"] == dr]
        mas = sub[sub["controller"] == "Safety_MAS"].sort_values(["site", "season"])
        for other in ["Rainfed", "Fixed_Interval", "Tuned_SMT", "Unconstrained_Policy"]:
            oth = sub[sub["controller"] == other].sort_values(["site", "season"])
            for metric in ["yield_t_ha", "irrigation_mm", "safety_violations"]:
                diff = mas[metric].to_numpy() - oth[metric].to_numpy()
                if np.all(diff == 0):
                    p_val = 1.0
                else:
                    _, p_val = wilcoxon(mas[metric].to_numpy(), oth[metric].to_numpy())
                stat_rows.append({
                    "dropout_rate": dr,
                    "comparison": f"Safety_MAS_vs_{other}",
                    "metric": metric,
                    "mas_mean": round(float(mas[metric].mean()), 3),
                    "other_mean": round(float(oth[metric].mean()), 3),
                    "wilcoxon_p": round(float(p_val), 6),
                })

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(RES_DIR / "dry_statistical_tests.csv", index=False)

    print("\n" + "=" * 78)
    print("DRY-SEASON BENCHMARK SUMMARY (6 Sites x 5 Dry Seasons)")
    print("=" * 78)
    print(summary.to_string(index=False))

    print("\n" + "=" * 78)
    print("DRY-SEASON WILCOXON SIGNED-RANK TESTS (Safety_MAS vs Baselines)")
    print("=" * 78)
    print(stat_df.to_string(index=False))

    print(
        f"\nSaved:\n"
        f"  {RES_DIR / 'dry_benchmark_raw_runs.csv'}\n"
        f"  {RES_DIR / 'dry_benchmark_summary.csv'}\n"
        f"  {RES_DIR / 'dry_statistical_tests.csv'}"
    )


if __name__ == "__main__":
    main()