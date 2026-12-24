# Fault-Tolerant, Safety-Constrained Multi-Agent System for Precision Maize Irrigation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reproducible codebase, harmonized geospatial datasets, simulation outputs, and publication figures accompanying the manuscript:

> **Fault-Tolerant, Safety-Constrained Multi-Agent System with Biophysical Simulation for Precision Maize Irrigation Under Intermittent Connectivity in Southwestern Nigeria**  
> David Chidozie Okereke, Adeolu Ademola Gboyega, and Racheal Shade Akinbo  
> Federal University of Technology, Akure (FUTA), Nigeria

---

## Overview

This repository implements a decoupled **four-agent Multi-Agent System (MAS)** coordinated through a persistent **SQLite Write-Ahead Logging (WAL) Blackboard**, wrapped in a **deterministic three-rule agronomic safety shield**, and coupled with **AquaCrop-OSPy** across six agro-ecological sites (five unique NASA POWER 0.5° × 0.5° weather clusters, 2015–2024) in Southwestern Nigeria:

- **SoilMonitoringAgent** (`SOIL_STATE`)
- **WeatherPredictionAgent** (`WEATHER_STATE`)
- **DecisionOrchestrationAgent** (`DECISIONS` + Deterministic Safety Shield)
- **ActuatorControlAgent** (`FEEDBACK`)

All raw datasets are preserved unmodified and indexed with SHA-256 checksums.

---

## Key Verified Results

- **Unified Five-Seed Dry-Season Audit** (`5 seeds × 5 weather clusters × 5 seasons`; *n* = 125 runs per controller-dropout pair; Holm–Bonferroni corrected Wilcoxon signed-rank tests at *n* = 25 cluster-year pairs):
  - **vs. `Tuned_SMT_Stale` DeepPerc:** −8.6% at 25% dropout (56.823 vs. 62.185 mm, *p*_Holm = 0.000240) and −22.7% at 50% dropout (57.490 vs. 74.405 mm, *p*_Holm = 0.000009).
  - **vs. `Unconstrained_Stale` DeepPerc:** −3.8% at 25% dropout (56.823 vs. 59.040 mm, *p*_Holm = 0.000294) and −15.9% at 50% dropout (57.490 vs. 68.356 mm, *p*_Holm = 0.000009).
  - **Irrigation saved (50% dropout):** 9.824 mm (−2.6%, 362.024 vs. 371.848 mm, *p*_Holm = 0.000192) with **zero yield loss** (14.778 t/ha, *p*_Holm = 1.000000).
- **Guardrail Activation Breakdown (50% dropout, 125 runs):** Rule 3 (stale-telemetry fallback) fired **4,883 times** (39.064/season), Rule 1 fired **3 times**, and Rule 2 fired **0 times**.
- **Cluster-Level Sensitivity (*n* = 5 clusters):** Uniform directional benefit across all five independent weather clusters (exact Wilcoxon floor *p* = 0.0625).
- **ETo Comparison (2015–2024, *n* = 3,653 days/cluster):** Hargreaves–Samani vs. FAO-56 Penman–Monteith yielded overall mean bias **+0.264 mm/day**, mean RMSE **0.726 mm/day**, and mean Pearson *r* = **0.659** (coastal `Ikeja_Lagos`: −0.595 mm/day; inland sites: +0.393 to +0.571 mm/day).
- **Process-Crash Durability:** Abrupt termination (`os._exit(1)` at commit #51 of 100) confirmed **51/51 committed-row survival** (`PRAGMA integrity_check = ok`) under both `synchronous=OFF` and `synchronous=FULL`.

---

## Repository Structure

```text
mas_irrigation_journal/
├── config/
│   └── settings.yaml              # Site coordinates, simulation parameters, paths
├── data/
│   ├── raw/                       # Unmodified soil JSONs & NASA POWER weather CSVs
│   └── reports/                   # SHA-256 checksum manifests & QC reports
├── src/
│   ├── 04_run_benchmarks.py       # Rainy-season & weather preparation pipeline
│   ├── ...                        # Stages 1–12 (data ingestion, WAL MAS, audits, figs)
│   ├── 13_eto_comparison.py       # Hargreaves–Samani vs. FAO-56 Penman–Monteith ETo
│   └── 14_eto_comparison_plot.py  # Generates Figure 1b (300 DPI)
├── results/
│   ├── stage13_eto_comparison.csv # ETo comparison metrics across 5 clusters
│   └── figures/
│       └── fig_eto_hg_vs_pm.png   # Figure 1b (HG vs. PM ETo comparison)
├── LICENSE
└── README.md
```

---

## Setup & Reproduction

### 1. Create a virtual environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install pandas numpy scipy matplotlib requests aquacrop scikit-learn pyyaml earthengine-api
```

### 2. Run the ETo Comparison & Figure 1b (Stages 13–14)
```powershell
python src/13_eto_comparison.py
python src/14_eto_comparison_plot.py
```

Outputs are saved to:
- `results/stage13_eto_comparison.csv`
- `results/figures/fig_eto_hg_vs_pm.png`

---

## Data Sources

- **Meteorology:** NASA POWER Agroclimatology API (daily, 2015–2024; 0.5° × 0.5° grid).
- **Soil:** ISRIC SoilGrids 250m v2.0 (0–5 cm), with fallback to OpenLandMap v02 (0 cm) and iSDAsoil v1 (0–20 cm, 30 m) for `Ikeja_Lagos`.
- **Crop Model:** AquaCrop-OSPy (default FAO maize parameters).

---

## License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) for details.

## Citation

If you use this codebase or dataset, please cite:

```bibtex
@misc{okereke2026mas_irrigation,
  author       = {Okereke, David Chidozie and Gboyega, Adeolu Ademola and Akinbo, Racheal Shade},
  title        = {Fault-Tolerant, Safety-Constrained Multi-Agent System with Biophysical Simulation for Precision Maize Irrigation Under Intermittent Connectivity in Southwestern Nigeria},
  year         = {2026},
  version      = {v1.0.0},
  url          = {https://github.com/Docziet/mas_irrigation_journal}
}
```