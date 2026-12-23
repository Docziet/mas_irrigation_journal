"""
Stage 13: One-line ETo Comparison — Hargreaves–Samani vs. FAO-56 Penman–Monteith
================================================================================
Compares daily reference evapotranspiration (ETo, mm/day) from Hargreaves–Samani
against full FAO-56 Penman–Monteith across the 2015–2024 NASA POWER records
for the 5 unique weather clusters in Southwestern Nigeria.

Output: results/stage13_eto_comparison.csv
"""

from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "settings.yaml"
RAW_WEATHER_DIR = ROOT / "data" / "raw"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

spec_b4 = importlib.util.spec_from_file_location("bench_rainy", ROOT / "src" / "04_run_benchmarks.py")
bench_rainy = importlib.util.module_from_spec(spec_b4)
spec_b4.loader.exec_module(bench_rainy)

UNIQUE_CLUSTER_SITES = [
    "Akure_Ondo",
    "Ibadan_Oyo",
    "Abeokuta_Ogun",
    "Osogbo_Osun",
    "Ikeja_Lagos",
]


def penman_monteith_eto(df: pd.DataFrame, lat_deg: float, elev_m: float = 200.0) -> np.ndarray:
    """Standard FAO-56 Penman–Monteith daily ETo (mm/day)."""
    phi = np.deg2rad(lat_deg)
    j = df["Date"].dt.dayofyear.to_numpy()
    t_min = df["T2M_MIN"].to_numpy(dtype=float)
    t_max = df["T2M_MAX"].to_numpy(dtype=float)
    t_mean = 0.5 * (t_min + t_max)
    rh = np.clip(df["RH2M"].to_numpy(dtype=float), 1.0, 100.0)
    u2 = np.maximum(df["WS2M"].to_numpy(dtype=float), 0.1)
    # NASA POWER ALLSKY_SFC_SW_DWN is in MJ/m2/day
    rs = np.maximum(df["ALLSKY_SFC_SW_DWN"].to_numpy(dtype=float), 0.0)

    # Atmospheric pressure (kPa) & psychrometric constant (kPa/°C)
    p = 101.3 * ((293.0 - 0.0065 * elev_m) / 293.0) ** 5.26
    gamma = 0.000665 * p

    # Slope of saturation vapor pressure curve (kPa/°C)
    delta = 4098.0 * (0.6108 * np.exp((17.27 * t_mean) / (t_mean + 237.3))) / ((t_mean + 237.3) ** 2)

    # Vapor pressures (kPa)
    es_min = 0.6108 * np.exp((17.27 * t_min) / (t_min + 237.3))
    es_max = 0.6108 * np.exp((17.27 * t_max) / (t_max + 237.3))
    es = 0.5 * (es_min + es_max)
    ea = es * (rh / 100.0)

    # Extraterrestrial & clear-sky solar radiation (MJ/m2/day)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * j / 365.0)
    decl = 0.409 * np.sin((2.0 * np.pi * j / 365.0) - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1.0, 1.0))
    ra = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.sin(ws)
    )
    rso = (0.75 + 2e-5 * elev_m) * ra

    # Net radiation (MJ/m2/day)
    rns = 0.77 * rs
    sigma = 4.903e-9
    rs_rso = np.clip(rs / np.maximum(rso, 1e-6), 0.3, 1.0)
    rnl = (
        sigma
        * (((t_max + 273.16) ** 4 + (t_min + 273.16) ** 4) / 2.0)
        * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.0)))
        * (1.35 * rs_rso - 0.35)
    )
    rn = rns - rnl

    # Daily FAO-56 Penman-Monteith ETo (G = 0)
    num = 0.408 * delta * rn + gamma * (900.0 / (t_mean + 273.0)) * u2 * (es - ea)
    den = delta + gamma * (1.0 + 0.34 * u2)
    return np.maximum(num / den, 0.1)


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rows = []
    for site in UNIQUE_CLUSTER_SITES:
        lat = float(cfg["sites"][site]["lat"])
        raw_files = list(RAW_WEATHER_DIR.glob(f"weather_{site}.csv"))
        if not raw_files:
            print(f"[SKIP] No raw weather file found for {site}")
            continue

        raw = pd.read_csv(raw_files[0])
        cols_lower = {c.lower(): c for c in raw.columns}
        if "date" in cols_lower:
            raw["Date"] = pd.to_datetime(raw[cols_lower["date"]].astype(str))
        elif {"year", "mo", "dy"}.issubset(cols_lower):
            raw["Date"] = pd.to_datetime(
                dict(
                    year=raw[cols_lower["year"]],
                    month=raw[cols_lower["mo"]],
                    day=raw[cols_lower["dy"]],
                )
            )
        elif {"year", "doy"}.issubset(cols_lower):
            raw["Date"] = pd.to_datetime(
                raw[cols_lower["year"]].astype(str) + raw[cols_lower["doy"]].astype(str).str.zfill(3),
                format="%Y%j",
            )
        else:
            raise KeyError(f"Could not find date column in {raw_files[0].name}. Columns: {list(raw.columns)}")

        # Reuse Hargreaves ETo from Stage 4
        hg_df = bench_rainy.prepare_weather(site, lat)[["Date", "ReferenceET"]].rename(
            columns={"ReferenceET": "ETo_HG"}
        )
        merged = pd.merge(raw, hg_df, on="Date", how="inner")
        eto_pm = penman_monteith_eto(merged, lat_deg=lat)
        eto_hg = merged["ETo_HG"].to_numpy(dtype=float)

        bias = float(np.mean(eto_hg - eto_pm))
        rmse = float(np.sqrt(np.mean((eto_hg - eto_pm) ** 2)))
        r = float(np.corrcoef(eto_hg, eto_pm)[0, 1])

        rows.append({
            "site": site,
            "n_days": len(merged),
            "mean_ETo_HG_mm_day": round(float(np.mean(eto_hg)), 3),
            "mean_ETo_PM_mm_day": round(float(np.mean(eto_pm)), 3),
            "bias_HG_minus_PM": round(bias, 3),
            "rmse_mm_day": round(rmse, 3),
            "pearson_r": round(r, 3),
        })

    if not rows:
        print("No matching weather CSVs found in data/raw/.")
        return

    out = pd.DataFrame(rows)
    out_path = RES_DIR / "stage13_eto_comparison.csv"
    out.to_csv(out_path, index=False)
    print("\n=== Hargreaves–Samani vs. FAO-56 Penman–Monteith ETo (2015–2024) ===")
    print(out.to_string(index=False))
    print(
        f"\nOverall mean bias: {out['bias_HG_minus_PM'].mean():+.3f} mm/day | "
        f"mean RMSE: {out['rmse_mm_day'].mean():.3f} mm/day | "
        f"mean r: {out['pearson_r'].mean():.3f}"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()