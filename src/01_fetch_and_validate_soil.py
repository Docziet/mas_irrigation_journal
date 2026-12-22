"""
Stage 1: Unified Multi-Source Soil Acquisition & Validation Pipeline
====================================================================
Fetches ISRIC SoilGrids 250m v2.0 (0-5 cm) for all 6 SW Nigeria sites.
Automatically falls back to OpenLandMap (0 cm) + iSDAsoil (0-20 cm)
only when a site has 0 valid SoilGrids pixels (e.g., Ikeja, Lagos).

Outputs:
  - data/raw/soil_<site>.json          (unified schema, untouched raw pull)
  - data/processed/soil_all_sites.csv  (analysis-ready table with full uncertainty)
  - data/reports/soil_quality_report.csv
  - data/reports/soil_checksums.sha256
"""

import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import yaml

try:
    import ee
except ImportError:
    raise SystemExit(
        "earthengine-api is not installed. Run:\n"
        "  pip install earthengine-api\n"
        "  earthengine authenticate"
    )

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "settings.yaml"
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
REP_DIR = ROOT / "data" / "reports"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def safe_round(val, digits=4):
    return None if val is None else round(float(val), digits)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_reducer():
    return (
        ee.Reducer.mean()
        .combine(ee.Reducer.median(), sharedInputs=True)
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
        .combine(ee.Reducer.minMax(), sharedInputs=True)
        .combine(ee.Reducer.count(), sharedInputs=True)
    )


def get_point_raw(image, band, point, scale, crs):
    res = image.reduceRegion(
        reducer=ee.Reducer.first(),
        geometry=point,
        scale=scale,
        crs=crs,
        maxPixels=10000,
    ).getInfo()
    return res.get(band)


def get_area_raw(image, band, region, scale, crs, max_pixels=2_000_000):
    res = image.reduceRegion(
        reducer=build_reducer(),
        geometry=region,
        scale=scale,
        crs=crs,
        maxPixels=max_pixels,
        tileScale=2,
    ).getInfo()
    return {
        "mean": res.get(f"{band}_mean"),
        "median": res.get(f"{band}_median"),
        "stddev": res.get(f"{band}_stdDev"),
        "min": res.get(f"{band}_min"),
        "max": res.get(f"{band}_max"),
        "count": int(res.get(f"{band}_count", 0) or 0),
    }


def get_total_pixels(region, scale, crs):
    ones = ee.Image.constant(1).rename("px")
    res = ones.reduceRegion(
        reducer=ee.Reducer.count(),
        geometry=region,
        scale=scale,
        crs=crs,
        maxPixels=2_000_000,
        tileScale=2,
    ).getInfo()
    return int(res.get("px", 0) or 0)


def check_bounds(prop, val, props_cfg):
    if val is None:
        return "missing"
    lo = props_cfg[prop]["min_valid"]
    hi = props_cfg[prop]["max_valid"]
    return "ok" if lo <= val <= hi else f"OUT_OF_BOUNDS[{lo},{hi}]"


def fetch_soilgrids_site(site, lat, lon, cfg):
    s = cfg["sampling"]
    crs = s["crs"]
    scale = s["scale_soilgrids_m"]
    depth = s["depth_label"]
    point = ee.Geometry.Point(lon, lat)
    primary_reg = point.buffer(s["primary_radius_m"])
    fallback_reg = point.buffer(s["fallback_radius_m"])

    layers = []
    for prop, meta in cfg["properties"].items():
        asset_id = f"projects/soilgrids-isric/{prop}_mean"
        band = f"{prop}_{depth}_mean"
        factor = meta["sg_divide_factor"]
        image = ee.Image(asset_id).select(band)

        point_raw = get_point_raw(image, band, point, scale, crs)
        area = get_area_raw(image, band, primary_reg, scale, crs)
        chosen_reg = primary_reg
        chosen_radius = s["primary_radius_m"]
        fallback_used = False

        if area["count"] < s["min_valid_pixels"]:
            fb_area = get_area_raw(image, band, fallback_reg, scale, crs)
            if fb_area["count"] > area["count"]:
                area = fb_area
                chosen_reg = fallback_reg
                chosen_radius = s["fallback_radius_m"]
                fallback_used = True

        total_px = get_total_pixels(chosen_reg, scale, crs)
        valid_frac = round(area["count"] / total_px, 4) if total_px > 0 else None

        pt_val = safe_round(point_raw / factor) if point_raw is not None else None
        mean_val = safe_round(area["mean"] / factor) if area["mean"] is not None else None
        med_val = safe_round(area["median"] / factor) if area["median"] is not None else None
        std_val = safe_round(area["stddev"] / factor) if area["stddev"] is not None else None

        rep_val = mean_val if mean_val is not None else pt_val
        rep_src = "area_mean" if mean_val is not None else ("exact_point_fallback" if pt_val is not None else "missing")

        layers.append({
            "name": prop,
            "source": "SoilGrids_250m_v2",
            "asset_id": asset_id,
            "band": band,
            "target_units": meta["target_units"],
            "native_depth": "0-5cm",
            "depth_comparable_to_0_5cm": True,
            "documentation_discrepancy_flag": False,
            "values": {
                "point_value": pt_val,
                "area_mean": mean_val,
                "area_median": med_val,
                "area_stddev": std_val,
                "valid_pixel_count": area["count"],
                "total_pixel_count": total_px,
                "valid_fraction": valid_frac,
                "sampling_radius_m": chosen_radius,
                "fallback_used": fallback_used,
                "representative_value": rep_val,
                "representative_source": rep_src,
            },
            "qc_status": check_bounds(prop, rep_val, cfg["properties"]),
        })

    return layers


def fetch_openlandmap_isda_fallback(site, lat, lon, cfg):
    """Fallback used ONLY when SoilGrids returns 0 valid pixels (e.g., Ikeja)."""
    s = cfg["sampling"]
    crs = s["crs"]
    radius = s["primary_radius_m"]
    point = ee.Geometry.Point(lon, lat)
    region = point.buffer(radius)
    total_olm = get_total_pixels(region, s["scale_openlandmap_m"], crs)
    total_isda = get_total_pixels(region, s["scale_isda_m"], crs)

    olm_specs = [
        ("bdod", "OpenLandMap/SOL/SOL_BULKDENS-FINEEARTH_USDA-4A1H_M/v02", "b0", lambda v: v / 100.0, True),
        ("clay", "OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02", "b0", lambda v: v, False),
        ("sand", "OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02", "b0", lambda v: v, False),
        ("soc", "OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02", "b0", lambda v: v / 5.0, False),
        ("phh2o", "OpenLandMap/SOL/SOL_PH-H2O_USDA-4C1A2A_M/v02", "b0", lambda v: v / 10.0, False),
    ]

    by_name = {}
    for prop, asset_id, band, fn, doc_flag in olm_specs:
        img = ee.Image(asset_id).select(band)
        pt_raw = get_point_raw(img, band, point, s["scale_openlandmap_m"], crs)
        area = get_area_raw(img, band, region, s["scale_openlandmap_m"], crs)
        pt_val = safe_round(fn(pt_raw)) if pt_raw is not None else None
        mean_val = safe_round(fn(area["mean"])) if area["mean"] is not None else None
        med_val = safe_round(fn(area["median"])) if area["median"] is not None else None
        std_val = safe_round(fn(area["stddev"])) if area["stddev"] is not None else None
        rep_val = mean_val if mean_val is not None else pt_val

        by_name[prop] = {
            "name": prop,
            "source": "OpenLandMap_v02",
            "asset_id": asset_id,
            "band": band,
            "target_units": cfg["properties"][prop]["target_units"],
            "native_depth": "0cm",
            "depth_comparable_to_0_5cm": False,
            "documentation_discrepancy_flag": doc_flag,
            "values": {
                "point_value": pt_val,
                "area_mean": mean_val,
                "area_median": med_val,
                "area_stddev": std_val,
                "valid_pixel_count": area["count"],
                "total_pixel_count": total_olm,
                "valid_fraction": round(area["count"] / total_olm, 4) if total_olm > 0 else None,
                "sampling_radius_m": radius,
                "fallback_used": True,
                "representative_value": rep_val,
                "representative_source": "area_mean" if mean_val is not None else "missing",
            },
            "qc_status": check_bounds(prop, rep_val, cfg["properties"]),
        }

    # Derived silt from OpenLandMap area means
    sand_m = by_name["sand"]["values"]["area_mean"]
    clay_m = by_name["clay"]["values"]["area_mean"]
    silt_val = safe_round(100.0 - sand_m - clay_m) if (sand_m is not None and clay_m is not None) else None
    by_name["silt"] = {
        "name": "silt",
        "source": "OpenLandMap_derived",
        "asset_id": "derived(100 - sand - clay)",
        "band": "derived",
        "target_units": "%",
        "native_depth": "0cm",
        "depth_comparable_to_0_5cm": False,
        "documentation_discrepancy_flag": False,
        "values": {
            "point_value": None,
            "area_mean": silt_val,
            "area_median": None,
            "area_stddev": None,
            "valid_pixel_count": min(
                by_name["sand"]["values"]["valid_pixel_count"],
                by_name["clay"]["values"]["valid_pixel_count"],
            ),
            "total_pixel_count": total_olm,
            "valid_fraction": None,
            "sampling_radius_m": radius,
            "fallback_used": True,
            "representative_value": silt_val,
            "representative_source": "derived_area_mean" if silt_val is not None else "missing",
        },
        "qc_status": check_bounds("silt", silt_val, cfg["properties"]),
    }

    # Nitrogen from iSDAsoil (0-20 cm, 30 m)
    n_asset = "ISDASOIL/Africa/v1/nitrogen_total"
    n_band = "mean_0_20"
    n_img = ee.Image(n_asset).select(n_band)
    n_fn = lambda v: math.exp(v / 100.0) - 1.0
    n_pt_raw = get_point_raw(n_img, n_band, point, s["scale_isda_m"], crs)
    n_area = get_area_raw(n_img, n_band, region, s["scale_isda_m"], crs)
    n_pt = safe_round(n_fn(n_pt_raw)) if n_pt_raw is not None else None
    n_mean = safe_round(n_fn(n_area["mean"])) if n_area["mean"] is not None else None

    by_name["nitrogen"] = {
        "name": "nitrogen",
        "source": "iSDAsoil_v1",
        "asset_id": n_asset,
        "band": n_band,
        "target_units": "g/kg",
        "native_depth": "0-20cm",
        "depth_comparable_to_0_5cm": False,
        "documentation_discrepancy_flag": False,
        "values": {
            "point_value": n_pt,
            "area_mean": n_mean,
            "area_median": safe_round(n_fn(n_area["median"])) if n_area["median"] is not None else None,
            "area_stddev": None,
            "valid_pixel_count": n_area["count"],
            "total_pixel_count": total_isda,
            "valid_fraction": round(n_area["count"] / total_isda, 4) if total_isda > 0 else None,
            "sampling_radius_m": radius,
            "fallback_used": True,
            "representative_value": n_mean,
            "representative_source": "area_mean" if n_mean is not None else "missing",
        },
        "qc_status": check_bounds("nitrogen", n_mean, cfg["properties"]),
    }

    return [by_name[p] for p in cfg["properties"].keys()]


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    ee_project = os.getenv("EE_PROJECT", cfg["ee_project"])
    ee.Initialize(project=ee_project)

    print("=" * 72)
    print("STAGE 1: UNIFIED SOIL ACQUISITION & VALIDATION")
    print("=" * 72)

    all_rows = []
    qc_rows = []
    checksums = []

    for site, coords in cfg["sites"].items():
        lat, lon = coords["lat"], coords["lon"]
        print(f"\n[{site}] ({lat}, {lon})")
        layers = fetch_soilgrids_site(site, lat, lon, cfg)
        valid_total = sum(l["values"]["valid_pixel_count"] for l in layers)

        sg_status = "ok"
        if valid_total == 0:
            print(f"  SoilGrids returned 0 valid pixels -> triggering OpenLandMap/iSDAsoil fallback")
            sg_status = "no_coverage_confirmed"
            layers = fetch_openlandmap_isda_fallback(site, lat, lon, cfg)

        record = {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "soilgrids_status": sg_status,
            "properties": {
                "site": site,
                "latitude": lat,
                "longitude": lon,
                "layers": layers,
            },
        }

        out_json = RAW_DIR / f"soil_{site}.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        checksums.append(f"{sha256_file(out_json)}  {out_json.name}")

        row = {"site": site, "lat": lat, "lon": lon, "soilgrids_status": sg_status}
        qc = {"site": site, "lat": lat, "lon": lon, "soilgrids_status": sg_status}

        for l in layers:
            p = l["name"]
            v = l["values"]
            # Preserve exact numeric 0.0 (never use `or ""`)
            rep = v["representative_value"]
            row[f"{p}_representative"] = "" if rep is None else rep
            row[f"{p}_units"] = l["target_units"]
            row[f"{p}_source"] = l["source"]
            row[f"{p}_depth"] = l["native_depth"]
            row[f"{p}_depth_comparable_0_5cm"] = l["depth_comparable_to_0_5cm"]
            row[f"{p}_area_median"] = "" if v["area_median"] is None else v["area_median"]
            row[f"{p}_area_stddev"] = "" if v["area_stddev"] is None else v["area_stddev"]
            row[f"{p}_valid_pixels"] = v["valid_pixel_count"]
            row[f"{p}_valid_fraction"] = "" if v["valid_fraction"] is None else v["valid_fraction"]
            row[f"{p}_radius_m"] = v["sampling_radius_m"]
            row[f"{p}_fallback_used"] = v["fallback_used"]
            row[f"{p}_doc_discrepancy"] = l["documentation_discrepancy_flag"]

            qc[f"{p}_representative"] = "" if rep is None else rep
            qc[f"{p}_source"] = l["source"]
            qc[f"{p}_valid_pixels"] = v["valid_pixel_count"]
            qc[f"{p}_qc_status"] = l["qc_status"]

            print(f"  {p:8s}: rep={str(rep):>8s} {l['target_units']:6s}  src={l['source']:19s}  n={v['valid_pixel_count']:>6d}  qc={l['qc_status']}")

        all_rows.append(row)
        qc_rows.append(qc)

    # Write processed CSV
    soil_csv = PROC_DIR / "soil_all_sites.csv"
    with open(soil_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # Write quality report CSV
    qc_csv = REP_DIR / "soil_quality_report.csv"
    with open(qc_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(qc_rows[0].keys()))
        writer.writeheader()
        writer.writerows(qc_rows)

    # Write SHA-256 checksums
    cs_path = REP_DIR / "soil_checksums.sha256"
    with open(cs_path, "w", encoding="utf-8") as f:
        f.write("\n".join(checksums) + "\n")

    print("\n" + "=" * 72)
    print("STAGE 1 COMPLETE")
    print("=" * 72)
    print(f"Raw JSONs:     {RAW_DIR}")
    print(f"Processed CSV: {soil_csv}")
    print(f"QC Report:     {qc_csv}")
    print(f"Checksums:     {cs_path}")


if __name__ == "__main__":
    main()