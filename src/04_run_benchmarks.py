"""
Stage 4: Multi-Site AquaCrop-OSPy Simulation & Fault-Injection Benchmark
========================================================================
Evaluates 5 irrigation control strategies across:
  - 6 Southwestern Nigeria sites (real SoilGrids/OpenLandMap + NASA POWER)
  - 5 growing seasons (2020-2024)
  - 4 network dropout rates (0%, 10%, 25%, 50%)

Outputs:
  - results/benchmark_raw_runs.csv
  - results/benchmark_summary.csv
  - results/statistical_tests.csv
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

# Import Stage 3 MAS classes cleanly (filename starts with digits)
spec = importlib.util.spec_from_file_location("mas_core", ROOT / "src" / "03_blackboard_mas.py")
mas_core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mas_core)

Blackboard = mas_core.Blackboard
SoilMonitoringAgent = mas_core.SoilMonitoringAgent
WeatherPredictionAgent = mas_core.WeatherPredictionAgent
DecisionOrchestrationAgent = mas_core.DecisionOrchestrationAgent
ActuatorControlAgent = mas_core.ActuatorControlAgent
DeterministicSafetyShield = mas_core.DeterministicSafetyShield


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def estimate_eto_hargreaves(df: pd.DataFrame, lat_deg: float) -> np.ndarray:
    """FAO-56 Hargreaves reference evapotranspiration (mm/day)."""
    doy = pd.to_datetime(df["date"]).dt.day_of_year.to_numpy()
    lat = np.deg2rad(lat_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(delta), -1.0, 1.0))
    ra = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat) * np.sin(delta) + np.cos(lat) * np.cos(delta) * np.sin(ws)
    )
    tmin = df["T2M_MIN"].to_numpy()
    tmax = df["T2M_MAX"].to_numpy()
    tmean = 0.5 * (tmin + tmax)
    tr = np.maximum(tmax - tmin, 0.1)
    # 0.408 converts MJ/m2/day to mm/day
    eto = 0.0023 * (tmean + 17.8) * np.sqrt(tr) * (0.408 * ra)
    return np.maximum(eto, 0.1)


def prepare_weather(site: str, lat: float) -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / f"weather_{site}.csv")
    df["Date"] = pd.to_datetime(df["date"])
    df["MinTemp"] = df["T2M_MIN"]
    df["MaxTemp"] = df["T2M_MAX"]
    df["Precipitation"] = df["PRECTOTCORR"].clip(lower=0.0)
    df["ReferenceET"] = estimate_eto_hargreaves(df, lat)
    return df[["MinTemp", "MaxTemp", "Precipitation", "ReferenceET", "Date"]]


def map_soil_type(sand: float, clay: float) -> str:
    """Map real SoilGrids/OpenLandMap sand & clay (%) to nearest AquaCrop soil class."""
    if sand >= 70 and clay < 15:
        return "LoamySand"
    if clay >= 27:
        return "ClayLoam"
    if sand >= 52 and clay >= 20:
        return "SandyClayLoam"
    if sand >= 52:
        return "SandyLoam"
    return "Loam"


def run_aquacrop_season(
    wdf: pd.DataFrame,
    year: int,
    soil_type: str,
    irr_depths: list[float] | None = None,
):
    start = f"{year}/04/01"
    end = f"{year}/09/30"
    season_w = wdf[(wdf["Date"] >= f"{year}-04-01") & (wdf["Date"] <= f"{year}-09-30")].copy()

    if irr_depths is None:
        irr_mgmt = IrrigationManagement(irrigation_method=0)  # Rainfed
    else:
        dates = season_w["Date"].iloc[: len(irr_depths)]
        sched = pd.DataFrame({"Date": dates, "Depth": irr_depths[: len(dates)]})
        irr_mgmt = IrrigationManagement(irrigation_method=3, Schedule=sched)

    model = AquaCropModel(
        sim_start_time=start,
        sim_end_time=end,
        weather_df=season_w,
        soil=Soil(soil_type=soil_type),
        crop=Crop("Maize", planting_date="04/01"),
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


def simulate_controller(
    controller: str,
    season_w: pd.DataFrame,
    dropout_rate: float,
    seed: int,
    bb: Blackboard,
):
    rng = np.random.default_rng(seed)
    n_days = len(season_w)
    rain = season_w["Precipitation"].to_numpy()
    eto = season_w["ReferenceET"].to_numpy()

    # Lightweight soil-moisture proxy solely to drive controller decisions
    sm = 0.65
    depths = []
    violations = 0
    latencies = []

    bb.reset()
    soil_agent = SoilMonitoringAgent(bb)
    weather_agent = WeatherPredictionAgent(bb)
    shield = DeterministicSafetyShield(rain_block_mm=10.0, sat_threshold=0.85, stale_max_mm=5.0)
    dec_agent = DecisionOrchestrationAgent(bb, shield=shield if controller == "Safety_MAS" else None)
    act_agent = ActuatorControlAgent(bb)

    for d in range(n_days):
        fc_rain = float(rain[d])
        dropped = bool(rng.random() < dropout_rate)

        # Proposed action per controller
        if controller == "Fixed_Interval":
            proposed = 10.0 if (d % 7 == 0) else 0.0
        elif controller == "Tuned_SMT":
            proposed = 12.0 if sm < 0.50 else 0.0
        elif controller in ("Unconstrained_Policy", "Safety_MAS"):
            if sm < 0.45:
                proposed = 15.0
            elif sm < 0.55 and fc_rain < 5.0:
                proposed = 8.0
            else:
                proposed = 0.0
        else:
            proposed = 0.0

        soil_agent.perceive_and_publish(d, sm, is_dropped=dropped)
        weather_agent.perceive_and_publish(d, fc_rain, is_dropped=dropped)
        dec = dec_agent.decide(d, proposed)
        applied = act_agent.execute(d)
        latencies.append(dec["latency_ms"])

        # Count agronomic safety violations (applied when rain>=10mm or waterlogged)
        if applied > 0 and (fc_rain >= 10.0 or sm >= 0.85):
            violations += 1

        depths.append(applied)
        # Update moisture proxy for next day's sensor reading
        sm = float(np.clip(sm + (rain[d] + applied - eto[d]) / 120.0, 0.15, 0.98))

    return depths, violations, float(np.mean(latencies))


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    soil_df = pd.read_csv(SOIL_CSV).set_index("site")

    years = [2020, 2021, 2022, 2023, 2024]
    dropouts = [0.0, 0.10, 0.25, 0.50]
    controllers = ["Rainfed", "Fixed_Interval", "Tuned_SMT", "Unconstrained_Policy", "Safety_MAS"]

    bb = Blackboard(ROOT / "data" / "processed" / "blackboard_bench.db")
    records = []

    print("=" * 78)
    print("STAGE 4: AQUACROP-OSPY MULTI-SITE & FAULT-INJECTION BENCHMARK")
    print("=" * 78)

    for site, coords in cfg["sites"].items():
        sand = float(soil_df.loc[site, "sand_representative"])
        clay = float(soil_df.loc[site, "clay_representative"])
        soil_type = map_soil_type(sand, clay)
        wdf = prepare_weather(site, coords["lat"])
        print(f"\n[{site}] soil={soil_type} (sand={sand:.1f}%, clay={clay:.1f}%)")

        for year in years:
            season_w = wdf[(wdf["Date"] >= f"{year}-04-01") & (wdf["Date"] <= f"{year}-09-30")].copy()
            rf_yield, _ = run_aquacrop_season(wdf, year, soil_type, irr_depths=None)

            for dr in dropouts:
                for ctrl in controllers:
                    if ctrl == "Rainfed":
                        y, irr, viol, lat_ms = rf_yield, 0.0, 0, 0.0
                    else:
                        seed = hash((site, year, dr, ctrl)) % (2**31 - 1)
                        depths, viol, lat_ms = simulate_controller(ctrl, season_w, dr, seed, bb)
                        y, irr = run_aquacrop_season(wdf, year, soil_type, irr_depths=depths)

                    wue = (y * 1000.0) / irr if irr > 0 else np.nan  # kg/ha per mm irrigation
                    yield_pres = (y / rf_yield * 100.0) if rf_yield > 0 else np.nan

                    records.append({
                        "site": site,
                        "soil_type": soil_type,
                        "year": year,
                        "dropout_rate": dr,
                        "controller": ctrl,
                        "yield_t_ha": round(y, 4),
                        "irrigation_mm": round(irr, 2),
                        "wue_kg_ha_mm": round(wue, 2) if np.isfinite(wue) else np.nan,
                        "yield_vs_rainfed_pct": round(yield_pres, 2) if np.isfinite(yield_pres) else np.nan,
                        "safety_violations": int(viol),
                        "mean_latency_ms": round(lat_ms, 4),
                    })

        print(f"  completed {len(years) * len(dropouts) * len(controllers)} runs")

    raw_df = pd.DataFrame(records)
    raw_df.to_csv(RES_DIR / "benchmark_raw_runs.csv", index=False)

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
    summary.to_csv(RES_DIR / "benchmark_summary.csv", index=False)

    # Paired Wilcoxon tests: Safety_MAS vs other controllers at each dropout rate
    stat_rows = []
    for dr in dropouts:
        sub = raw_df[raw_df["dropout_rate"] == dr]
        mas = sub[sub["controller"] == "Safety_MAS"].sort_values(["site", "year"])
        for other in ["Fixed_Interval", "Tuned_SMT", "Unconstrained_Policy"]:
            oth = sub[sub["controller"] == other].sort_values(["site", "year"])
            for metric in ["irrigation_mm", "safety_violations"]:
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
    stat_df.to_csv(RES_DIR / "statistical_tests.csv", index=False)

    print("\n" + "=" * 78)
    print("BENCHMARK SUMMARY (Averaged across 6 Sites x 5 Years)")
    print("=" * 78)
    print(summary.to_string(index=False))

    print("\n" + "=" * 78)
    print("WILCOXON SIGNED-RANK TESTS (Safety_MAS vs Baselines)")
    print("=" * 78)
    print(stat_df.to_string(index=False))

    print(
        f"\nSaved:\n"
        f"  {RES_DIR / 'benchmark_raw_runs.csv'}\n"
        f"  {RES_DIR / 'benchmark_summary.csv'}\n"
        f"  {RES_DIR / 'statistical_tests.csv'}"
    )


if __name__ == "__main__":
    main()