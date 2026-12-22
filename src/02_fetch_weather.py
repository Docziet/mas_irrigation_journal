"""
Stage 2: NASA POWER Daily Weather Acquisition & Validation Pipeline
===================================================================
Fetches 10 years (2015-2024) of daily meteorological data for all
6 Southwestern Nigeria sites from the NASA POWER API.

Outputs:
  - data/raw/weather_<site>.csv
  - data/reports/weather_quality_report.csv
  - data/reports/weather_checksums.sha256
"""

import csv
import hashlib
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "settings.yaml"
RAW_DIR = ROOT / "data" / "raw"
REP_DIR = ROOT / "data" / "reports"

PARAMS = [
    "T2M_MIN",
    "T2M_MAX",
    "PRECTOTCORR",
    "RH2M",
    "WS2M",
    "ALLSKY_SFC_SW_DWN",
]


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_nasa_power(lat: float, lon: float, start: str, end: str, base_url: str) -> pd.DataFrame:
    query_params = {
        "parameters": ",".join(PARAMS),
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": start,
        "end": end,
        "format": "JSON",
    }
    resp = requests.get(base_url, params=query_params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()

    daily = payload["properties"]["parameter"]
    dates = sorted(daily[PARAMS[0]].keys())

    rows = []
    for d in dates:
        row = {"date": pd.to_datetime(d, format="%Y%m%d").strftime("%Y-%m-%d")}
        for p in PARAMS:
            val = daily[p].get(d, None)
            # NASA POWER uses -999 for missing values
            if val is None or val <= -990:
                row[p] = None
            else:
                row[p] = round(float(val), 4)
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    w = cfg["weather"]
    start, end, base_url = w["start_date"], w["end_date"], w["nasa_power_base_url"]

    print("=" * 72)
    print(f"STAGE 2: NASA POWER WEATHER ACQUISITION ({start} to {end})")
    print("=" * 72)

    qc_rows = []
    checksums = []

    for site, coords in cfg["sites"].items():
        lat, lon = coords["lat"], coords["lon"]
        print(f"\n[{site}] ({lat}, {lon}) ... fetching")
        df = fetch_nasa_power(lat, lon, start, end, base_url)

        out_csv = RAW_DIR / f"weather_{site}.csv"
        df.to_csv(out_csv, index=False)
        checksums.append(f"{sha256_file(out_csv)}  {out_csv.name}")

        missing_counts = {p: int(df[p].isna().sum()) for p in PARAMS}
        total_missing = sum(missing_counts.values())
        annual_rain = round(df["PRECTOTCORR"].sum() / (len(df) / 365.25), 1)

        qc_row = {
            "site": site,
            "lat": lat,
            "lon": lon,
            "n_days": len(df),
            "start_date": df["date"].min(),
            "end_date": df["date"].max(),
            "mean_annual_rain_mm": annual_rain,
            "total_missing_cells": total_missing,
            "qc_status": "ok" if total_missing == 0 else f"MISSING({total_missing})",
        }
        for p in PARAMS:
            qc_row[f"{p}_missing"] = missing_counts[p]
        qc_rows.append(qc_row)

        print(
            f"  days={len(df)}  mean_rain={annual_rain:.1f} mm/yr  "
            f"Tmin={df['T2M_MIN'].min():.1f}..{df['T2M_MIN'].max():.1f} C  "
            f"Tmax={df['T2M_MAX'].min():.1f}..{df['T2M_MAX'].max():.1f} C  "
            f"missing={total_missing}"
        )

    qc_path = REP_DIR / "weather_quality_report.csv"
    with open(qc_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(qc_rows[0].keys()))
        writer.writeheader()
        writer.writerows(qc_rows)

    cs_path = REP_DIR / "weather_checksums.sha256"
    with open(cs_path, "w", encoding="utf-8") as f:
        f.write("\n".join(checksums) + "\n")

    print("\n" + "=" * 72)
    print("STAGE 2 COMPLETE")
    print("=" * 72)
    print(f"Raw CSVs:   {RAW_DIR}")
    print(f"QC Report:  {qc_path}")
    print(f"Checksums:  {cs_path}")


if __name__ == "__main__":
    main()