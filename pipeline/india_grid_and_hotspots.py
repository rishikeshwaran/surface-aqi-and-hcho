"""
Extracts Sentinel-5P TROPOMI L3 (HCHO, NO2, SO2, CO, O3) over India's land boundary
via Google Earth Engine for both study periods:
  - Crop burning: 2025-10-01 to 2025-11-30
  - Forest fires: 2026-03-01 to 2026-05-31

Runs:
  1. Z-score anomaly detection + DBSCAN spatial clustering on Sentinel-5P HCHO (mol/m^2)
  2. NASA FIRMS fire-proximity + ERA5 wind transport context
  3. Multi-target surface pollutant & CPCB AQI prediction using trained models
Exports:
  - public/data/s5p_hcho_dbscan_hotspots.json
  - public/data/india_study_predictions.json
  - outputs/reports/hcho_fire_analysis.json
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import ee
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from pipeline.cpcb import evaluate_cpcb_aqi
from pipeline.gee_aod import extract_india_land_modis_aod
from pipeline.gee_s5p import S5P_BANDS, init_gee

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
PUBLIC_DATA = ROOT / "public" / "data"
REPORTS = ROOT / "outputs" / "reports"

PERIODS = {
    "crop_burning_2025": ("2025-10-01", "2025-11-30", "Crop Burning (Oct–Nov 2025)"),
    "forest_fires_2026": ("2026-03-01", "2026-05-31", "Forest Fires (Mar–May 2026)"),
}


def name_india_region(lat: float, lon: float) -> str:
    if 29.0 <= lat <= 32.8 and 73.5 <= lon <= 77.5:
        return "Punjab–Haryana Crop Burning Belt"
    if 25.0 <= lat <= 29.5 and 76.5 <= lon <= 85.5:
        return "Indo-Gangetic Plain (Delhi–UP–Bihar)"
    if 21.0 <= lat <= 25.5 and 77.0 <= lon <= 86.5:
        return "Central India Forest & Industrial Belt"
    if 22.0 <= lat <= 29.0 and 88.0 <= lon <= 97.0:
        return "Northeast India / Eastern Himalayas"
    if 8.0 <= lat <= 18.0 and 74.0 <= lon <= 81.5:
        return "Peninsular / Southern India"
    return "Western / Peninsular India"


def _haversine_km(lat1, lon1, lat2_arr, lon2_arr):
    r = 6371.0
    la1, lo1 = np.radians(lat1), np.radians(lon1)
    la2, lo2 = np.radians(lat2_arr), np.radians(lon2_arr)
    a = np.sin((la2 - la1) / 2.0) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def extract_india_land_s5p(start_date: str, end_date: str, scale_m: int = 85000) -> pd.DataFrame:
    """Sample period-mean Sentinel-5P TROPOMI L3 clipped strictly to India's land boundary."""
    init_gee("air-quality-project-519205")
    india = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").filter(ee.Filter.eq("country_na", "India")).geometry()
    end_next = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    img_list = []
    for var_key, (col_id, band_name) in S5P_BANDS.items():
        ic = ee.ImageCollection(col_id).filterDate(start_date, end_next).filterBounds(india)
        if var_key != "co":
            ic = ic.map(lambda im: im.updateMask(im.select("cloud_fraction").lt(0.3)))
        mean_im = ic.select([band_name]).mean().rename(f"s5p_{var_key}").clip(india)
        img_list.append(mean_im)

    stacked = ee.Image.cat(img_list).addBands(ee.Image.pixelLonLat())
    pts = stacked.sample(region=india, scale=scale_m, geometries=False).getInfo()
    rows = []
    for feat in pts.get("features", []):
        p = feat.get("properties", {})
        if p.get("latitude") is None or p.get("longitude") is None:
            continue
        rows.append({
            "lat": round(float(p["latitude"]), 3),
            "lon": round(float(p["longitude"]), 3),
            "s5p_no2": p.get("s5p_no2"),
            "s5p_so2": p.get("s5p_so2"),
            "s5p_co": p.get("s5p_co"),
            "s5p_o3": p.get("s5p_o3"),
            "s5p_hcho": p.get("s5p_hcho"),
        })
    return pd.DataFrame(rows)


def run_all():
    era5 = pd.read_csv(RAW / "weather" / "era5_india_daily.csv")
    firms = pd.read_csv(RAW / "fire" / "firms_india_combined.csv", usecols=["latitude", "longitude", "acq_date", "frp"])
    schema = json.loads((MODELS / "multi_target_evaluation.json").read_text(encoding="utf-8"))
    features = schema["features"]

    loaded_models = {}
    for tgt in ("pm25", "pm10", "no2", "so2", "co", "o3"):
        mp = MODELS / f"{tgt}_best_model.pkl"
        if mp.exists():
            with open(mp, "rb") as f:
                loaded_models[tgt] = pickle.load(f)

    hotspot_out = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "source": "Sentinel-5P TROPOMI L3 (GEE)", "units": "mol/m^2", "periods": {}}
    grid_out = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "source": "SkyAQI Trained Models (S5P GEE + MODIS MAIAC AOD + ERA5 CDS + NASA FIRMS)", "periods": {}}

    for p_key, (start_d, end_d, label) in PERIODS.items():
        print(f"Processing {label} ({start_d}..{end_d})...", flush=True)
        s5p_grid = extract_india_land_s5p(start_d, end_d, scale_m=85000)
        aod_grid = extract_india_land_modis_aod(start_d, end_d, scale_m=85000)
        if not aod_grid.empty:
            s5p_grid["lat_r"] = s5p_grid["lat"].round(2)
            s5p_grid["lon_r"] = s5p_grid["lon"].round(2)
            aod_grid["lat_r"] = aod_grid["lat"].round(2)
            aod_grid["lon_r"] = aod_grid["lon"].round(2)
            s5p_grid = pd.merge(s5p_grid, aod_grid[["lat_r", "lon_r", "modis_aod"]].drop_duplicates(["lat_r", "lon_r"]), on=["lat_r", "lon_r"], how="left").drop(columns=["lat_r", "lon_r"])
        else:
            s5p_grid["modis_aod"] = np.nan
        print(f"  India land grid cells: {len(s5p_grid)}", flush=True)

        # Period-mean ERA5 snapped to 0.5 deg
        e_sub = era5[(era5["date"] >= start_d) & (era5["date"] <= end_d)].copy()
        e_mean = e_sub.groupby(["lat", "lon"], as_index=False)[
            ["temp_c", "rh_pct", "wind_speed_ms", "wind_dir_deg", "pressure_hpa", "pblh_m", "cloud_cover_pct", "precip_mm"]
        ].mean()
        s5p_grid["lat_05"] = (s5p_grid["lat"] * 2.0).round() / 2.0
        s5p_grid["lon_05"] = (s5p_grid["lon"] * 2.0).round() / 2.0
        e_mean["lat_05"] = (e_mean["lat"] * 2.0).round() / 2.0
        e_mean["lon_05"] = (e_mean["lon"] * 2.0).round() / 2.0
        merged = pd.merge(s5p_grid, e_mean.drop(columns=["lat", "lon"]), on=["lat_05", "lon_05"], how="left")

        # FIRMS fires in period within 100 km of each grid cell
        f_sub = firms[(firms["acq_date"] >= start_d) & (firms["acq_date"] <= end_d)]
        f_lats = f_sub["latitude"].to_numpy(dtype=np.float64)
        f_lons = f_sub["longitude"].to_numpy(dtype=np.float64)
        f_frp = pd.to_numeric(f_sub["frp"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        fc_list, frp_list = [], []
        for _, r in merged.iterrows():
            m_box = (np.abs(f_lats - r["lat"]) <= 1.0) & (np.abs(f_lons - r["lon"]) <= 1.1)
            if not np.any(m_box):
                fc_list.append(0)
                frp_list.append(0.0)
                continue
            d = _haversine_km(r["lat"], r["lon"], f_lats[m_box], f_lons[m_box])
            m = d <= 100.0
            fc_list.append(int(np.sum(m)))
            frp_list.append(round(float(np.sum(f_frp[m_box][m])), 1))

        merged["fires_100km_0_2d"] = [round(x / 60.0, 2) for x in fc_list]
        merged["fire_frp_mw_100km"] = [round(x / 60.0, 2) for x in frp_list]
        merged["period_fires_100km"] = fc_list
        mid_doy = pd.Timestamp(start_d).day_of_year + 30
        merged["doy_sin"] = np.sin(2.0 * np.pi * mid_doy / 365.0)
        merged["doy_cos"] = np.cos(2.0 * np.pi * mid_doy / 365.0)
        merged["aod_pblh_ratio"] = merged["modis_aod"] / (merged["pblh_m"] / 1000.0).clip(lower=0.15)

        # Predict all 6 pollutants + official CPCB AQI
        X_g = merged[features]
        for tgt, model in loaded_models.items():
            merged[f"pred_{tgt}"] = np.clip(model.predict(X_g), 0.0, None)

        aqi_rows = []
        for _, r in merged.iterrows():
            aqi_info = evaluate_cpcb_aqi({
                "pm25": r.get("pred_pm25"),
                "pm10": r.get("pred_pm10"),
                "no2": r.get("pred_no2"),
                "so2": r.get("pred_so2"),
                "co": r.get("pred_co"),
                "o3": r.get("pred_o3"),
            })
            aqi_rows.append(aqi_info)
        aqi_df = pd.DataFrame(aqi_rows)
        merged = pd.concat([merged.reset_index(drop=True), aqi_df.reset_index(drop=True)], axis=1)

        # HCHO Z-score + DBSCAN clustering on real Sentinel-5P HCHO
        hcho_df = merged.dropna(subset=["s5p_hcho"]).copy()
        mean_h = float(hcho_df["s5p_hcho"].mean())
        std_h = max(float(hcho_df["s5p_hcho"].std(ddof=0)), 1e-8)
        hcho_df["zscore"] = (hcho_df["s5p_hcho"] - mean_h) / std_h
        hot = hcho_df[hcho_df["zscore"] >= 1.5].copy()
        if len(hot) >= 3:
            labels = DBSCAN(eps=2.0, min_samples=3).fit_predict(hot[["lat", "lon"]].to_numpy())
            hot["cluster_id"] = labels
        else:
            hot["cluster_id"] = -1

        clusters = []
        for cid, grp in hot[hot["cluster_id"] >= 0].groupby("cluster_id"):
            clat, clon = float(grp["lat"].mean()), float(grp["lon"].mean())
            clusters.append({
                "cluster_id": int(cid),
                "region_name": name_india_region(clat, clon),
                "center_lat": round(clat, 2),
                "center_lon": round(clon, 2),
                "cell_count": int(len(grp)),
                "max_zscore": round(float(grp["zscore"].max()), 2),
                "mean_hcho_mol_m2": round(float(grp["s5p_hcho"].mean()), 6),
                "total_fires_100km": int(grp["period_fires_100km"].sum()),
                "mean_wind_ms": round(float(grp["wind_speed_ms"].mean()), 2),
            })

        hotspot_out["periods"][p_key] = {
            "label": label,
            "baseline_mean_mol_m2": round(mean_h, 6),
            "baseline_std_mol_m2": round(std_h, 6),
            "z_threshold": 1.5,
            "hotspot_cells": int(len(hot)),
            "dbscan_clusters": clusters,
            "points": [
                {
                    "lat": float(r["lat"]),
                    "lon": float(r["lon"]),
                    "hcho_mol_m2": round(float(r["s5p_hcho"]), 6),
                    "zscore": round(float(r["zscore"]), 2),
                    "cluster_id": int(r["cluster_id"]),
                    "region_name": name_india_region(float(r["lat"]), float(r["lon"])),
                    "fires_100km": int(r["period_fires_100km"]),
                    "wind_ms": round(float(r["wind_speed_ms"]), 2) if pd.notna(r["wind_speed_ms"]) else None,
                    "wind_dir_deg": round(float(r["wind_dir_deg"]), 1) if pd.notna(r["wind_dir_deg"]) else None,
                }
                for _, r in hot.iterrows()
            ],
        }

        grid_out["periods"][p_key] = {
            "label": label,
            "cell_count": int(len(merged)),
            "mean_aqi": round(float(merged["cpcb_overall_aqi"].dropna().mean()), 1),
            "cells": [
                {
                    "lat": float(r["lat"]),
                    "lon": float(r["lon"]),
                    "cpcb_aqi": int(r["cpcb_overall_aqi"]) if pd.notna(r["cpcb_overall_aqi"]) else None,
                    "category": r["aqi_category"],
                    "dominant": r["dominant_pollutant"],
                    "pm25": round(float(r["pred_pm25"]), 1) if pd.notna(r.get("pred_pm25")) else None,
                    "pm10": round(float(r["pred_pm10"]), 1) if pd.notna(r.get("pred_pm10")) else None,
                    "no2": round(float(r["pred_no2"]), 1) if pd.notna(r.get("pred_no2")) else None,
                    "so2": round(float(r["pred_so2"]), 1) if pd.notna(r.get("pred_so2")) else None,
                    "co": round(float(r["pred_co"]), 2) if pd.notna(r.get("pred_co")) else None,
                    "o3": round(float(r["pred_o3"]), 1) if pd.notna(r.get("pred_o3")) else None,
                    "s5p_hcho": round(float(r["s5p_hcho"]), 6) if pd.notna(r.get("s5p_hcho")) else None,
                    "modis_aod": round(float(r["modis_aod"]), 3) if pd.notna(r.get("modis_aod")) else None,
                    "pblh_m": round(float(r["pblh_m"]), 0) if pd.notna(r.get("pblh_m")) else None,
                }
                for _, r in merged.iterrows()
            ],
        }

    PUBLIC_DATA.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (PUBLIC_DATA / "s5p_hcho_dbscan_hotspots.json").write_text(json.dumps(hotspot_out, indent=2), encoding="utf-8")
    (PUBLIC_DATA / "india_study_predictions.json").write_text(json.dumps(grid_out, indent=2), encoding="utf-8")
    (REPORTS / "s5p_hcho_dbscan_hotspots.json").write_text(json.dumps(hotspot_out, indent=2), encoding="utf-8")
    print("DONE: Saved s5p_hcho_dbscan_hotspots.json & india_study_predictions.json", flush=True)


if __name__ == "__main__":
    run_all()
