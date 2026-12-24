"""
SkyAQI — Complete Scientific Satellite & ML Pipeline (ISRO BAH 2026 PS3)

Modes:
  1. Offline Satellite + CPCB Mode (Real INSAT-3D, Sentinel-5P, CPCB, Weather, FIRMS):
       python training.py --mode offline --data-dir ./data/raw
     Reads:
       - data/raw/insat3d/     (.h5, .he5, .nc, .csv)
       - data/raw/sentinel5p/  (.nc, .nc4, .csv)
       - data/raw/cpcb/        (.csv)
       - data/raw/weather/     (.csv)
       - data/raw/fire/        (.csv)

  2. Live Open-Meteo CAMS + NASA FIRMS Mode (explicitly labeled as CAMS/NWP):
       python training.py --fetch-live --scope punjab
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.cpcb import ingest_cpcb_directory
from pipeline.hcho_fire import analyze_hcho_and_fires
from pipeline.insat3d import ingest_insat3d_directory
from pipeline.modeling import train_and_evaluate
from pipeline.preprocess import build_combined_dataset
from pipeline.sentinel5p import ingest_sentinel5p_directory
from pipeline.visualize import generate_all_plots

ROOT = Path(__file__).resolve().parent
PUBLIC_DATA_DIR = ROOT / "public" / "data"

SCOPES = {
    "punjab":     {"bounds": (29.5, 32.6, 73.8, 77.0),  "rows": 6, "cols": 6},
    "nw-india":   {"bounds": (27.5, 33.4, 72.5, 78.4),  "rows": 7, "cols": 7},
    "tamil-nadu": {"bounds": (8.1, 13.55, 76.25, 80.35), "rows": 7, "cols": 6},
    "all-india":  {"bounds": (8.0, 34.5, 68.5, 92.5),   "rows": 7, "cols": 7},
}

FIRMS_URLS = {
    "N20": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_Asia_7d.csv",
    "N21": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_South_Asia_7d.csv",
    "MODIS": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_South_Asia_7d.csv",
}


def pm25_to_subindex(pm: float) -> int:
    breakpoints = [
        (0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200),
        (90, 120, 201, 300), (120, 250, 301, 400), (250, 380, 401, 500),
    ]
    for lo, hi, alo, ahi in breakpoints:
        if lo <= pm <= hi:
            return round((ahi - alo) / (hi - lo) * (pm - lo) + alo)
    return 500 if pm > 380 else 0


def http_get_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "SkyAQI-Pipeline/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_live_cams_and_firms(scope_name: str):
    cfg = SCOPES[scope_name]
    lat_min, lat_max, lon_min, lon_max = cfg["bounds"]
    lats = np.linspace(lat_min, lat_max, cfg["rows"])
    lons = np.linspace(lon_min, lon_max, cfg["cols"])
    pts = [(round(float(la), 2), round(float(lo), 2)) for la in lats for lo in lons]

    lat_s = ",".join(str(p[0]) for p in pts)
    lon_s = ",".join(str(p[1]) for p in pts)

    print(f"[1] Fetching live Open-Meteo CAMS + Weather ({len(pts)} cells, 7d history)...")
    aq_url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat_s}&longitude={lon_s}"
        "&hourly=pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,aerosol_optical_depth,formaldehyde"
        "&past_days=6&forecast_days=1&timezone=Asia/Kolkata"
    )
    wx_url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat_s}&longitude={lon_s}"
        "&hourly=temperature_2m,relative_humidity_2m,precipitation,cloud_cover,wind_speed_10m,wind_direction_10m,surface_pressure,boundary_layer_height"
        "&past_days=6&forecast_days=1&timezone=Asia/Kolkata"
    )

    aq_data = json.loads(http_get_text(aq_url))
    wx_data = json.loads(http_get_text(wx_url))
    if not isinstance(aq_data, list):
        aq_data = [aq_data]
    if not isinstance(wx_data, list):
        wx_data = [wx_data]

    now_iso = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%dT%H")
    rows = []
    for (lat, lon), aq, wx in zip(pts, aq_data, wx_data):
        ah, wh = aq["hourly"], wx["hourly"]
        for t_idx, ts in enumerate(ah["time"]):
            if ts[:13] > now_iso:
                continue
            pm25 = ah["pm2_5"][t_idx]
            aod = ah["aerosol_optical_depth"][t_idx]
            pblh = wh["boundary_layer_height"][t_idx]
            if pm25 is None or aod is None or pblh is None:
                continue
            spd_ms = (wh["wind_speed_10m"][t_idx] or 0.0) / 3.6
            wdir = float(wh["wind_direction_10m"][t_idx] or 0.0)
            pblh_km = max(float(pblh) / 1000.0, 0.15)
            doy = datetime.strptime(ts[:10], "%Y-%m-%d").timetuple().tm_yday
            rows.append({
                "station": f"CAMS_{lat}_{lon}",
                "lat": lat,
                "lon": lon,
                "timestamp": ts,
                "date": ts[:10],
                "pm25": float(pm25),
                "aod": float(aod),
                "pblh_m": float(pblh),
                "aod_pblh_ratio": float(aod) / pblh_km,
                "hcho": float(ah["formaldehyde"][t_idx] or 0.0),
                "temp_c": float(wh["temperature_2m"][t_idx] or 20.0),
                "rh_pct": float(wh["relative_humidity_2m"][t_idx] or 50.0),
                "precip_mm": float(wh["precipitation"][t_idx] or 0.0),
                "cloud_cover_pct": float(wh["cloud_cover"][t_idx] or 0.0),
                "wind_speed_ms": spd_ms,
                "wind_dir_deg": wdir,
                "pressure_hpa": float(wh["surface_pressure"][t_idx] or 1000.0),
                "doy_sin": math.sin(2.0 * math.pi * doy / 365.0),
                "doy_cos": math.cos(2.0 * math.pi * doy / 365.0),
                "source": "Open-Meteo CAMS (Alternative to Sentinel-5P)",
            })

    df = pd.DataFrame(rows)
    print(f"    Collected {len(df)} CAMS/NWP paired observations.")

    print("[2] Fetching live NASA FIRMS active fire feeds...")
    fire_rows = []
    for src, url in FIRMS_URLS.items():
        try:
            text = http_get_text(url)
            for r in csv.DictReader(io.StringIO(text)):
                la, lo = float(r["latitude"]), float(r["longitude"])
                if lat_min <= la <= lat_max and lon_min <= lo <= lon_max:
                    fire_rows.append({
                        "lat": round(la, 4),
                        "lon": round(lo, 4),
                        "date": r["acq_date"],
                        "source": src,
                        "frp": float(r.get("frp") or 0.0),
                        "confidence": r.get("confidence", ""),
                    })
        except Exception as exc:
            print(f"    {src}: skipped ({exc})")

    return df, pd.DataFrame(fire_rows)


def _load_csv_dir(directory: Path) -> pd.DataFrame:
    if not directory.exists():
        return pd.DataFrame()
    files = sorted(f for f in directory.iterdir() if f.is_file() and f.suffix.lower() == ".csv")
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def run_offline_pipeline(data_dir: Path):
    print(f"[1] Ingesting offline datasets from {data_dir} ...")
    insat_df, insat_meta = ingest_insat3d_directory(data_dir / "insat3d")
    s5p_df, s5p_meta = ingest_sentinel5p_directory(data_dir / "sentinel5p")
    cpcb_df, cpcb_meta = ingest_cpcb_directory(data_dir / "cpcb")
    weather_df = _load_csv_dir(data_dir / "weather")
    fires_df = _load_csv_dir(data_dir / "fire")

    print(f"    INSAT-3D pixels:    {len(insat_df)} ({len(insat_meta)} files)")
    print(f"    Sentinel-5P pixels: {len(s5p_df)} ({len(s5p_meta)} files)")
    print(f"    CPCB ground rows:   {len(cpcb_df)} ({len(cpcb_meta)} files)")
    print(f"    Weather rows:       {len(weather_df)}")
    print(f"    NASA FIRMS fires:   {len(fires_df)}")

    if cpcb_df.empty:
        raise SystemExit(
            "ERROR: No valid CPCB ground-truth CSV found in data/raw/cpcb/. "
            "Place CPCB station CSV files there or run with --fetch-live for CAMS reanalysis mode."
        )

    combined_df, quality_report = build_combined_dataset(
        cpcb_df=cpcb_df,
        insat_df=insat_df,
        s5p_df=s5p_df,
        weather_df=weather_df,
        fires_df=fires_df,
        out_csv=ROOT / "data" / "processed" / "combined_training_dataset.csv",
        report_dir=ROOT / "outputs" / "reports",
    )

    has_insat = int(combined_df["insat_aod"].notna().sum()) > 0
    has_s5p = int(combined_df["hcho_mol_m2"].notna().sum()) > 0
    prov = (
        "actual_insat3d_sentinel5p_cpcb"
        if (has_insat and has_s5p)
        else "actual_cpcb_partial_satellite"
    )

    eval_metrics = train_and_evaluate(
        combined_df,
        target_col="pm25",
        model_dir=ROOT / "models",
        processed_dir=ROOT / "data" / "processed",
        data_provenance=prov,
    )

    hcho_source_df = s5p_df if not s5p_df.empty else pd.DataFrame()
    hcho_fire = analyze_hcho_and_fires(
        hcho_source_df,
        fires_df,
        weather_df=weather_df,
        out_path=ROOT / "outputs" / "reports" / "hcho_fire_analysis.json",
    )

    val_preds = pd.read_csv(ROOT / "data" / "processed" / "validation_predictions.csv")
    plots = generate_all_plots(
        eval_metrics, val_preds, combined_df, hcho_fire,
        out_dir=ROOT / "public" / "outputs" / "plots",
    )

    # Save dashboard-readable summary
    PUBLIC_DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "offline_satellite_cpcb",
        "data_provenance": prov,
        "ingestion": {
            "insat3d_files": insat_meta,
            "sentinel5p_files": s5p_meta,
            "cpcb_files": cpcb_meta,
        },
        "quality_report": quality_report,
        "evaluation": eval_metrics,
        "hcho_fire": hcho_fire,
        "plots": [f"/outputs/plots/{Path(p).name}" for p in plots],
    }
    (PUBLIC_DATA_DIR / "offline_pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Offline pipeline complete. Best model: {eval_metrics['best_model']} | Plots: {len(plots)}")


def run_live_cams_pipeline(scope_name: str):
    df, fires_df = fetch_live_cams_and_firms(scope_name)
    eval_metrics = train_and_evaluate(
        df,
        target_col="pm25",
        model_dir=ROOT / "models",
        processed_dir=ROOT / "data" / "processed",
        data_provenance=f"live_cams_nwp_reanalysis ({scope_name}) — NOT INSAT-3D or physical CPCB",
    )
    hcho_fire = analyze_hcho_and_fires(
        df[["lat", "lon", "timestamp", "hcho", "source"]].copy(),
        fires_df,
        weather_df=df,
        out_path=ROOT / "outputs" / "reports" / "hcho_fire_analysis.json",
    )
    val_preds = pd.read_csv(ROOT / "data" / "processed" / "validation_predictions.csv")
    plots = generate_all_plots(
        eval_metrics, val_preds, df, hcho_fire,
        out_dir=ROOT / "public" / "outputs" / "plots",
    )
    PUBLIC_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (PUBLIC_DATA_DIR / "model_metrics.json").write_text(json.dumps(eval_metrics, indent=2), encoding="utf-8")
    print(f"\n[DONE] Live CAMS/NWP pipeline complete ({scope_name}). Best model: {eval_metrics['best_model']} | Plots: {len(plots)}")


def main():
    parser = argparse.ArgumentParser(description="SkyAQI Scientific Satellite & ML Pipeline")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--fetch-live", action="store_true", help="Alias for --mode live (CAMS + FIRMS)")
    parser.add_argument("--scope", choices=list(SCOPES.keys()), default="punjab")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"), help="Root directory containing insat3d/, sentinel5p/, cpcb/, weather/, fire/")
    args = parser.parse_args()

    print("=" * 60)
    print("SkyAQI — Scientific Satellite, Ground-Truth & ML Pipeline")
    print("=" * 60)

    if args.fetch_live or args.mode == "live":
        run_live_cams_pipeline(args.scope)
    else:
        run_offline_pipeline(Path(args.data_dir))


if __name__ == "__main__":
    main()
