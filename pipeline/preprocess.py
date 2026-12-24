"""
Phase 4 & 5 — Spatial-Temporal Matching, Cloud Filtering & Data Quality Report

Combines:
  - CPCB ground stations (target: surface pm25 in ug/m^3)
  - INSAT-3D AOD (MOSDAC)
  - Sentinel-5P TROPOMI HCHO (mol/m^2)
  - Weather / ERA5 (temp_c, rh_pct, wind_speed_ms, wind_dir_deg, pressure_hpa, pblh_m, cloud_cover_pct, precip_mm)
  - NASA FIRMS active fires (fire count & FRP within 100 km, 0-2 days prior)

Generates:
  - data/processed/combined_training_dataset.csv
  - outputs/reports/data_quality_report.json
  - outputs/reports/data_quality_report.md
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def haversine_km_vec(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    la1, lo1 = np.radians(lat1), np.radians(lon1)
    la2, lo2 = np.radians(lat2), np.radians(lon2)
    dla = la2 - la1
    dlo = lo2 - lo1
    a = np.sin(dla / 2.0) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _match_nearest(
    target_df: pd.DataFrame,
    source_df: pd.DataFrame,
    value_cols: list[str],
    prefix: str,
    max_km: float = 25.0,
    max_hours: float = 12.0,
) -> pd.DataFrame:
    out = target_df.copy()
    for c in value_cols:
        out[c] = np.nan
    out[f"{prefix}_dist_km"] = np.nan
    out[f"{prefix}_time_diff_h"] = np.nan

    if source_df.empty or target_df.empty:
        return out

    src = source_df.copy()
    src["_ts"] = pd.to_datetime(src["timestamp"], errors="coerce", utc=True)
    src = src.dropna(subset=["_ts", "lat", "lon"])
    if src.empty:
        return out

    src_lats = src["lat"].to_numpy(dtype=np.float64)
    src_lons = src["lon"].to_numpy(dtype=np.float64)
    src_ts = src["_ts"].astype("int64").to_numpy() / 3.6e12  # hours since epoch

    tgt_ts = pd.to_datetime(out["timestamp"], errors="coerce", utc=True).astype("int64").to_numpy() / 3.6e12

    for idx, row in out.iterrows():
        t_h = tgt_ts[out.index.get_loc(idx)]
        time_diffs = np.abs(src_ts - t_h)
        cand_mask = time_diffs <= max_hours
        if not np.any(cand_mask):
            continue
        dists = haversine_km_vec(float(row["lat"]), float(row["lon"]), src_lats[cand_mask], src_lons[cand_mask])
        best_local = int(np.argmin(dists))
        best_dist = float(dists[best_local])
        if best_dist > max_km:
            continue
        src_row = src.iloc[np.where(cand_mask)[0][best_local]]
        for c in value_cols:
            if c in src_row:
                out.at[idx, c] = src_row[c]
        out.at[idx, f"{prefix}_dist_km"] = round(best_dist, 2)
        out.at[idx, f"{prefix}_time_diff_h"] = round(float(time_diffs[cand_mask][best_local]), 2)

    return out


def _attach_fire_proximity(
    df: pd.DataFrame,
    fires_df: pd.DataFrame,
    radius_km: float = 100.0,
    lookback_days: int = 2,
) -> pd.DataFrame:
    out = df.copy()
    out["fires_100km_0_2d"] = 0
    out["fire_frp_mw_100km"] = 0.0
    if fires_df.empty or df.empty:
        return out

    f = fires_df.copy()
    date_col = "date" if "date" in f.columns else "acq_date"
    f["_ts"] = pd.to_datetime(f[date_col], errors="coerce", utc=True)
    f = f.dropna(subset=["_ts", "lat", "lon"])
    if f.empty:
        return out

    f_lats = f["lat"].to_numpy(dtype=np.float64)
    f_lons = f["lon"].to_numpy(dtype=np.float64)
    f_frp = pd.to_numeric(f.get("frp", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    f_days = f["_ts"].astype("int64").to_numpy() / 8.64e13

    tgt_days = pd.to_datetime(out["timestamp"], errors="coerce", utc=True).astype("int64").to_numpy() / 8.64e13

    for pos, idx in enumerate(out.index):
        lag = tgt_days[pos] - f_days
        t_mask = (lag >= -0.5) & (lag <= lookback_days + 0.5)
        if not np.any(t_mask):
            continue
        dists = haversine_km_vec(float(out.at[idx, "lat"]), float(out.at[idx, "lon"]), f_lats[t_mask], f_lons[t_mask])
        s_mask = dists <= radius_km
        if np.any(s_mask):
            out.at[idx, "fires_100km_0_2d"] = int(np.sum(s_mask))
            out.at[idx, "fire_frp_mw_100km"] = round(float(np.sum(f_frp[t_mask][s_mask])), 2)
    return out


def build_combined_dataset(
    cpcb_df: pd.DataFrame,
    insat_df: pd.DataFrame,
    s5p_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    fires_df: pd.DataFrame,
    out_csv: str | Path = "data/processed/combined_training_dataset.csv",
    report_dir: str | Path = "outputs/reports",
    max_cloud_pct: float = 80.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Spatially and temporally align all datasets around CPCB ground-truth rows,
    apply cloud filtering, engineer physics features, and generate a quality report.
    """
    if cpcb_df.empty:
        raise ValueError("Cannot build combined dataset: CPCB ground-truth DataFrame is empty.")

    df = cpcb_df.copy()

    # 1. Match INSAT-3D AOD (preferred)
    df = _match_nearest(df, insat_df, ["insat_aod"], prefix="insat", max_km=30.0, max_hours=6.0)

    # 2. Match Sentinel-5P HCHO (mol/m^2)
    df = _match_nearest(df, s5p_df, ["hcho_mol_m2", "qa_value"], prefix="s5p", max_km=30.0, max_hours=12.0)

    # 3. Match Weather / ERA5
    wx_cols = [c for c in ["temp_c", "rh_pct", "wind_speed_ms", "wind_dir_deg", "pressure_hpa", "pblh_m", "cloud_cover_pct", "precip_mm"] if c in weather_df.columns]
    df = _match_nearest(df, weather_df, wx_cols, prefix="wx", max_km=50.0, max_hours=3.0)

    # 4. Attach NASA FIRMS fire proximity
    df = _attach_fire_proximity(df, fires_df, radius_km=100.0, lookback_days=2)

    # 5. Cloud-cover flag & physics feature engineering
    if "cloud_cover_pct" in df.columns:
        df["cloud_contaminated"] = (df["cloud_cover_pct"] >= max_cloud_pct).astype(int)
    else:
        df["cloud_contaminated"] = 0

    if "pblh_m" in df.columns:
        pblh_km = (df["pblh_m"] / 1000.0).clip(lower=0.15)
        df["aod_pblh_ratio"] = df["insat_aod"] / pblh_km
    else:
        df["aod_pblh_ratio"] = np.nan

    ts = pd.to_datetime(df["timestamp"], utc=True)
    df["doy_sin"] = np.sin(2.0 * np.pi * ts.dt.day_of_year / 365.0)
    df["doy_cos"] = np.cos(2.0 * np.pi * ts.dt.day_of_year / 365.0)

    # Save processed dataset
    out_p = Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, index=False)

    # Build data quality report
    missing_pct = {c: round(float(df[c].isna().mean() * 100.0), 1) for c in df.columns}
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": int(len(df)),
        "unique_stations": int(df["station"].nunique()),
        "date_range_utc": [str(ts.min()), str(ts.max())],
        "matching_rules": {
            "insat3d_max_km": 30.0,
            "insat3d_max_hours": 6.0,
            "sentinel5p_max_km": 30.0,
            "sentinel5p_max_hours": 12.0,
            "weather_max_km": 50.0,
            "weather_max_hours": 3.0,
            "firms_radius_km": 100.0,
            "firms_lookback_days": 2,
            "cloud_threshold_pct": max_cloud_pct,
        },
        "source_coverage": {
            "insat3d_matched_rows": int(df["insat_aod"].notna().sum()),
            "sentinel5p_matched_rows": int(df["hcho_mol_m2"].notna().sum()),
            "cloud_flagged_rows": int(df["cloud_contaminated"].sum()),
            "complete_cpcb_aqi_rows": int(df["is_complete_cpcb_aqi"].sum()) if "is_complete_cpcb_aqi" in df.columns else 0,
        },
        "missingness_pct": missing_pct,
        "assumptions": [
            "Surface PM2.5 (ug/m3) from CPCB stations is the ground-truth training target; other CPCB pollutants are excluded from model inputs to prevent target leakage.",
            "INSAT-3D AOD is dimensionless (550nm) and matched within 30 km and +/-6 hours.",
            "Sentinel-5P HCHO preserves original mol/m^2 units and requires qa_value >= 0.5.",
            "Missing meteorological/satellite features in ML pipelines are imputed using training-fold medians only.",
        ],
    }

    rep_dir = Path(report_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "data_quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# SkyAQI Data Quality Report",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        f"- Combined Rows: **{report['total_rows']}** across **{report['unique_stations']}** stations",
        f"- INSAT-3D AOD Matched: **{report['source_coverage']['insat3d_matched_rows']}** rows",
        f"- Sentinel-5P HCHO Matched: **{report['source_coverage']['sentinel5p_matched_rows']}** rows",
        f"- Cloud Flagged (>= {max_cloud_pct}%): **{report['source_coverage']['cloud_flagged_rows']}** rows",
        f"- Complete CPCB AQI (>=3 pollutants incl. PM): **{report['source_coverage']['complete_cpcb_aqi_rows']}** rows",
        "\n## Key Assumptions",
        *[f"- {a}" for a in report["assumptions"]],
    ]
    (rep_dir / "data_quality_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    return df, report
