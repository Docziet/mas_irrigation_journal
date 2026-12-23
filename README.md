# Fault-Tolerant, Safety-Constrained Multi-Agent System for Precision Maize Irrigation

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Simulator: AquaCrop-OSPy](https://img.shields.io/badge/Simulator-AquaCrop--OSPy-orange.svg)](https://github.com/aquacropos/aquacrop)

Reproducible codebase, harmonized multi-source datasets, and benchmark outputs for the manuscript:

> **Fault-Tolerant, Safety-Constrained Multi-Agent System with Biophysical Simulation for Precision Maize Irrigation Under Intermittent Connectivity in Southwestern Nigeria**  
> David Chidozie Okereke, Adeolu Ademola Gboyega, & Racheal Shade Akinbo  
> Federal University of Technology, Akure (FUTA), Nigeria

---

## Overview

This repository implements a decoupled four-agent Multi-Agent System (MAS) coordinated via a persistent **SQLite Write-Ahead Logging (WAL) Blackboard** and wrapped in a three-rule **deterministic safety shield**:

1. **Rule 1 (Heavy Rain Blocking):** Blocks irrigation when live forecast rainfall >= 10.0 mm/day.
2. **Rule 2 (Waterlogging Prevention):** Blocks irrigation when live soil moisture fraction >= 0.85.
3. **Rule 3 (Stale-Telemetry Fallback):** Conservatively caps or blocks irrigation when soil telemetry is flagged `is_stale = True` during connectivity outages.

The system is grounded in SHA-256 checksum-verified soil data (**ISRIC SoilGrids 250m v2.0**, with documented **OpenLandMap v02** and **iSDAsoil v1** fallbacks at Ikeja, Lagos) and 10 years (2015–2024) of daily **NASA POWER** meteorological records across **6 sites in Southwestern Nigeria** (5 unique 0.5° × 0.5° weather clusters), evaluated inside **AquaCrop-OSPy**.

---

## Repository Structure

```text
mas_irrigation_journal/
├── config/
│   └── settings.yaml                        # Study sites, thresholds, and simulation config
├── data/
│   ├── raw/                                 # Unmodified SoilGrids/NASA POWER pulls
│   ├── processed/                           # Harmonized soil_all_sites.csv & SQLite DBs
│   └── reports/                             # SHA-256 checksum manifests and QC logs
├── src/
│   ├── 01_fetch_soil.py                     # Stage 1: Soil data acquisition & QC
│   ├── 02_fetch_weather.py                  # Stage 2: NASA POWER weather & FAO-56 Hargreaves ETo
│   ├── 03_blackboard_mas.py                 # Stage 3: 4-agent SQLite WAL Blackboard & Safety Shield
│   ├── 04_run_benchmarks.py                 # Stage 4: Rainy-season benchmark (600 runs)
│   ├── 05_run_dry_season.py                 # Stage 5: Dry-season stress test (600 runs)
│   ├── 06_generate_figures.py               # Stage 6: Core 300-DPI figures (Figures 2–5)
│   ├── 07_coupled_audit_benchmark.py        # Stage 7: AquaCrop DeepPerc & latency ablation
│   ├── 08_audit_plot.py                     # Stage 8: Audit visualization
│   ├── 09_shield_ablation_and_crash_test.py # Stage 9: Unconstrained_Stale & crash-recovery test
│   ├── 10_shield_isolation_plot.py          # Stage 10: Shield isolation plot
│   ├── 11_unified_audit_benchmark.py        # Stage 11: Unified multi-seed audit (5 seeds, n=125/row)
│   └── 12_unified_audit_plots.py            # Stage 12: Final Figures 6 & 7 (300 DPI)
└── results/
    ├── figures/                             # Generated 300-DPI manuscript PNG figures
    └── *.csv                                # Raw and summarized benchmark outputs
```

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/Docziet/mas_irrigation_journal.git
cd mas_irrigation_journal

# 2. Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux/macOS:
# source venv/bin/activate

# 3. Install dependencies
pip install earthengine-api pandas numpy scipy matplotlib requests aquacrop scikit-learn pyyaml

# 4. Run the unified multi-seed audit & generate final figures
python src/11_unified_audit_benchmark.py
python src/12_unified_audit_plots.py
```

---

## Key Headline Results (Unified Multi-Seed Dry-Season Audit)

Evaluated across **5 fixed deterministic seeds (`[0, 1, 2, 3, 4]`) × 5 independent NASA POWER weather clusters × 5 dry seasons (`n = 125` runs per controller-dropout pair)**, with Holm–Bonferroni correction applied within each 9-test family (`n = 25` cluster-year pairs):

| Dropout | Comparison | Metric | Safety_MAS | Baseline | Change | p_Holm (n=25) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 25% | vs. `Tuned_SMT_Stale` | `DeepPerc` (mm) | 56.823 | 62.185 | −8.6% | 0.000213 |
| 50% | vs. `Tuned_SMT_Stale` | `DeepPerc` (mm) | 57.490 | 74.405 | −22.7% | 0.000001 |
| 50% | vs. `Unconstrained_Stale` | `DeepPerc` (mm) | 57.490 | 68.356 | −15.9% | 0.000001 |
| 50% | vs. `Unconstrained_Stale` | Irrigation (mm) | 362.024 | 371.848 | −9.824 mm | 0.000165 |
| 50% | vs. `Unconstrained_Stale` | Yield (t/ha) | 14.778 | 14.778 | 0.0% | 1.000000 |

* **Rule-activation attribution:** Rule 3 (stale-telemetry fallback) drives the dry-season drainage reduction (`1,919` activations at 25% dropout; `4,883` at 50% dropout vs. `2–3` for Rule 1 and `0` for Rule 2).
* **Architecture & crash-recovery test:** `SingleProcess_Dict` (`0.0004 ms/step`), `FourAgent_SQLite_WAL (synchronous=OFF)` (`0.4106 ms/step`), `FourAgent_SQLite_WAL (synchronous=FULL)` (`12.7949 ms/step`). Both WAL modes survived abrupt subprocess termination (`os._exit(1)` at commit #51 of 100) with **51/51 committed rows intact** and `PRAGMA integrity_check = ok` (note: full OS/power-loss `fsync` durability strictly requires `synchronous=FULL`).

---

## Citation

If you use this code or harmonized dataset in your research, please cite our manuscript (and the Zenodo archive DOI once minted):

```bibtex
@article{okereke2026mas_irrigation,
  title   = {Fault-Tolerant, Safety-Constrained Multi-Agent System with Biophysical Simulation for Precision Maize Irrigation Under Intermittent Connectivity in Southwestern Nigeria},
  author  = {Okereke, David Chidozie and Gboyega, Adeolu Ademola and Akinbo, Racheal Shade},
  journal = {Scientific Journal of Computer Science (SJCS)},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).