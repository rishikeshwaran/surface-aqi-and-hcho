# SkyAQI — Satellite-Based Surface AQI & HCHO Hotspot Intelligence

**ISRO Bharatiya Antariksh Hackathon 2026 — Problem Statement 3**  
Live Deployment: https://surface-aqi-and-hcho.vercel.app/

SkyAQI combines a real-time **React 19 + Vite + Leaflet** web dashboard, a **Node.js / Vercel Serverless** API backend, and a **Python** satellite/ML processing pipeline (`pipeline/` + `training.py`) to estimate surface PM₂.₅ and Indian CPCB AQI across unmonitored regions, detect formaldehyde (HCHO) anomalies, and analyze biomass-burning and meteorological transport across **Punjab**, **NW India**, **Tamil Nadu**, and **All India**.

---

## 1. Architecture

```text
├── api/index.mjs                 # Vercel serverless entrypoint -> handleApiRequest()
├── vercel.json                   # Vercel rewrites (/api/* -> /api/index?__path=...)
├── server/
│   ├── index.mjs                 # Unified Node HTTP + Vercel request router & 10-min cache
│   ├── aqi.mjs                   # Official Indian CPCB NAQI breakpoints & wind vectors
│   ├── ml.mjs                    # Live 5-fold CV Ridge ablation (Raw vs PBLH-corrected AOD)
│   ├── satellite.mjs             # Live ESA Copernicus Sentinel-5P catalog + NASA GIBS WMTS
│   └── ground.mjs                # CPCB CSV parser, OpenAQ v3 & WAQI adapters, residual metrics
├── pipeline/                     # Scientific Python satellite & ML modules
│   ├── insat3d.py                # INSAT-3D/3DR AOD reader (.h5/.he5/.nc/.csv, QA & fill-value filtering)
│   ├── sentinel5p.py             # Sentinel-5P L2__HCHO__ reader (.nc/.csv, qa_value>=0.5, mol/m^2)
│   ├── cpcb.py                   # CPCB ground-truth ingestion & single-vs-complete AQI rules
│   ├── preprocess.py             # Spatial-temporal matching, cloud filtering, data quality report
│   ├── modeling.py               # Leakage-free Ridge, Random Forest & XGBoost + GroupKFold/TimeSplit
│   ├── hcho_fire.py              # HCHO z-score anomalies + NASA FIRMS lag correlation & caveats
│   └── visualize.py              # Generates 7 scientific evaluation PNG charts
├── training.py                   # CLI orchestrator (--mode offline | --fetch-live)
├── tests/test_pipeline.py        # Unit & integration tests (HDF5, NetCDF4, CPCB, ML, plots)
└── src/                          # React 19 + Leaflet dashboard (4 tabs, 4 scopes)
```

---

## 2. Dataset Sources & Access Requirements

| Dataset | Live Web App | Offline Python Pipeline | Access / Credentials |
| --- | --- | --- | --- |
| **Satellite AOD (MODIS MAIAC / INSAT-3D Hook)** | Study ML mode displays **MODIS MAIAC 550nm AOD** (`MCD19A2`, GEE) | `pipeline/gee_aod.py` (`MODIS/061/MCD19A2_GRANULES`); `datasets new/insat3d/` priority hook | GEE (`air-quality-project-519205`); INSAT-3D hook ready for MOSDAC |
| **Sentinel-5P TROPOMI L2** | Live overpass catalog + Study ML India land grid | `pipeline/gee_s5p.py` (`NO2`, `SO2`, `CO`, `O3`, `HCHO`) | GEE (`earthengine authenticate`) |
| **Open-Meteo CAMS + Weather** | Live gridded pollutants & weather (labeled **`Model Data`**) | Optional `--fetch-live` mode only | Zero API key required |
| **NASA FIRMS Active Fires** | Live 7-day South Asia CSVs | `datasets new/nasa firms/*.zip` (1,444,192 detections) | Zero API key required |
| **CPCB Ground Truth** | OpenAQ v3 (`OPENAQ_API_KEY`) + 1-click CSV upload | `datasets new/cpcb/*.xlsx,.csv` + `OpenAQ_v3` | CPCB CCR Excel + `OPENAQ_API_KEY` |

---

### One-Command Re-Run When You Add New CPCB State Files
Drop any new CPCB `.xlsx` or `.csv` files into `datasets new/cpcb/` and run:
```bash
.\.venv\Scripts\python.exe -m pipeline.run_study
.\.venv\Scripts\python.exe -m pipeline.india_grid_and_hotspots
```
It automatically ingests the new stations, fetches GEE Sentinel-5P + MODIS MAIAC AOD for them, merges ERA5 + NASA FIRMS, retrains all 6 pollutant models, and updates all 7 charts + India land-grid predictions.

---

## 3. Installation & Setup

```bash
# 1. Node.js dependencies
npm install

# 2. Python scientific & ML environment
python -m venv .venv
.\.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

---

## 4. Exact Commands to Run

### A. Run the Full-Stack Dashboard Locally
```bash
npm run dev
# Opens Vite frontend at http://localhost:5173/ proxying /api/* -> http://localhost:3001/
```

### B. Run the Offline Scientific Satellite + CPCB Pipeline
Place your downloaded files into `data/raw/insat3d/`, `data/raw/sentinel5p/`, `data/raw/cpcb/`, `data/raw/weather/`, and `data/raw/fire/`, then run:
```bash
.\.venv\Scripts\python.exe training.py --mode offline --data-dir ./data/raw
```
Outputs:
- `data/processed/combined_training_dataset.csv`
- `outputs/reports/data_quality_report.json` & `.md`
- `outputs/reports/hcho_fire_analysis.json`
- `models/pm25_best_model.pkl`, `models/feature_schema.json`, `models/evaluation_metrics.json`
- `public/outputs/plots/*.png` (7 charts) and `public/data/offline_pipeline_summary.json`

### C. Run Live CAMS + NASA FIRMS ML Training (Explicitly Labeled as CAMS/NWP)
```bash
.\.venv\Scripts\python.exe training.py --fetch-live --scope punjab
```

### D. Run Automated Tests & Production Build
```bash
.\.venv\Scripts\python.exe -m unittest tests/test_pipeline.py -v
npm run build
```

---

## 5. Deployment (Vercel + Offline Processing)

Heavy HDF5/NetCDF4 satellite ingestion and XGBoost/Random Forest training run offline via `training.py` (since Vercel serverless functions have execution and bundle-size limits). Pre-computed evaluation artifacts and charts in `public/data/` and `public/outputs/plots/` are served statically alongside the live Node.js serverless API (`api/index.mjs` + `vercel.json`):

```bash
npx vercel --prod
```
Optional Vercel Environment Variables: `OPENAQ_API_KEY`, `WAQI_TOKEN`.

---

## 6. Scientific Limitations

1. **CAMS vs. Satellite L2 & Physical CPCB:** When offline INSAT-3D / Sentinel-5P / CPCB files are not supplied, the live dashboard clearly labels gridded air quality and HCHO as **Copernicus CAMS atmospheric model outputs**—never claiming CAMS AOD is INSAT-3D AOD.
2. **CPCB AQI Completeness Rule:** Single-pollutant PM₂.₅ sub-indices are explicitly distinguished from complete CPCB NAQI (which requires >= 3 pollutants including PM₂.₅ or PM₁₀).
3. **Correlation vs. Causation:** Fire-to-HCHO lag correlations (`0d–3d`) indicate statistical association; proving causal smoke transport requires back-trajectory modeling (e.g., HYSPLIT) and photochemical lifetime accounting.

---

## 7. Five-Minute Hackathon Demonstration Sequence

1. **Minute 1 (`Surface AQI Map`):** Show live CPCB AQI across `Punjab`, `Tamil Nadu`, and `All India`, switch layers (`CPCB AQI` → `AOD` → `PBLH`), and toggle the real `NASA GIBS MODIS AOD` satellite raster.
2. **Minute 2 (`Wind & City Benchmark`):** Inspect the live 10m wind streamlines and switch to `Indian Cities` to compare `Chennai` vs. `Delhi` live AQI, PBLH, and 150 km fire proximity.
3. **Minute 3 (`Fire → HCHO Live`):** Play the 7-day NASA FIRMS fire animation (FRP-scaled) alongside CAMS HCHO z-score hotspots and `Lag 0d..+3d` correlations.
4. **Minute 4 (`Methodology & CPCB Ground Truth`):** Show live Sentinel-5P TROPOMI overpasses from Copernicus Data Space, upload a CPCB CSV via `⬆ Upload CPCB CSV` to show live ground-truth RMSE/MAE/Bias, and inspect the 7 Python ML evaluation plots.
5. **Minute 5 (`Reproducibility`):** Show `training.py --mode offline` and `tests/test_pipeline.py` passing for real HDF5/NetCDF4 ingestion.
