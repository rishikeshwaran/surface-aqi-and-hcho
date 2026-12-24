"""
Phase 4 & Task 6 — CPCB Ground-Truth Ingestion & Verified Indian CPCB AQI

Implements official CPCB National Air Quality Index (NAQI) rules:
  - Breakpoints for PM2.5 (24h), PM10 (24h), NO2 (24h), SO2 (24h),
    CO (8h, mg/m^3), O3 (8h), NH3 (24h), and Pb (24h).
  - Minimum data-availability rule: Overall CPCB AQI is ONLY valid when at least
    3 pollutants are present AND at least one is PM2.5 or PM10.
  - Explicitly distinguishes single-pollutant PM2.5 sub-index from full CPCB AQI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

INDIA_BBOX = (6.0, 38.0, 66.0, 98.0)

# (c_lo, c_hi, i_lo, i_hi)
CPCB_BREAKPOINTS = {
    "pm25": [(0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200), (90, 120, 201, 300), (120, 250, 301, 400), (250, 380, 401, 500)],
    "pm10": [(0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200), (250, 350, 201, 300), (350, 430, 301, 400), (430, 510, 401, 500)],
    "no2":  [(0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200), (180, 280, 201, 300), (280, 400, 301, 400), (400, 520, 401, 500)],
    "so2":  [(0, 40, 0, 50), (40, 80, 51, 100), (80, 380, 101, 200), (380, 800, 201, 300), (800, 1600, 301, 400), (1600, 2400, 401, 500)],
    "co":   [(0, 1.0, 0, 50), (1.0, 2.0, 51, 100), (2.0, 10, 101, 200), (10, 17, 201, 300), (17, 34, 301, 400), (34, 51, 401, 500)],
    "o3":   [(0, 50, 0, 50), (50, 100, 51, 100), (100, 168, 101, 200), (168, 208, 201, 300), (208, 748, 301, 400), (748, 1000, 401, 500)],
    "nh3":  [(0, 200, 0, 50), (200, 400, 51, 100), (400, 800, 101, 200), (800, 1200, 201, 300), (1200, 1800, 301, 400), (1800, 2400, 401, 500)],
    "pb":   [(0, 0.5, 0, 50), (0.5, 1.0, 51, 100), (1.0, 2.0, 101, 200), (2.0, 3.0, 201, 300), (3.0, 3.5, 301, 400), (3.5, 5.0, 401, 500)],
}


def compute_sub_index(pollutant: str, value: float | None) -> int | None:
    if value is None or pd.isna(value) or not np.isfinite(value) or value < 0:
        return None
    bps = CPCB_BREAKPOINTS.get(pollutant)
    if not bps:
        return None
    for c_lo, c_hi, i_lo, i_hi in bps:
        if c_lo <= value <= c_hi:
            return int(round(((i_hi - i_lo) / (c_hi - c_lo)) * (value - c_lo) + i_lo))
    return 500 if value > bps[-1][1] else 0


def aqi_category(aqi: int | None) -> str:
    if aqi is None:
        return "Insufficient Data"
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Satisfactory"
    if aqi <= 200:
        return "Moderate"
    if aqi <= 300:
        return "Poor"
    if aqi <= 400:
        return "Very Poor"
    return "Severe"


def evaluate_cpcb_aqi(row: dict[str, Any]) -> dict[str, Any]:
    """
    Calculate pollutant sub-indices and overall CPCB AQI only if >= 3 pollutants
    are present AND at least one particulate (PM2.5 or PM10) is available.
    """
    subs = {p: compute_sub_index(p, row.get(p)) for p in CPCB_BREAKPOINTS}
    valid = {k: v for k, v in subs.items() if v is not None}
    has_particulate = ("pm25" in valid) or ("pm10" in valid)
    is_complete_aqi = (len(valid) >= 3) and has_particulate

    pm25_sub = subs.get("pm25")
    if is_complete_aqi:
        dom = max(valid, key=valid.get)
        overall = valid[dom]
        return {
            "pm25_sub_index": pm25_sub,
            "cpcb_overall_aqi": overall,
            "aqi_category": aqi_category(overall),
            "dominant_pollutant": dom.upper(),
            "valid_pollutant_count": len(valid),
            "is_complete_cpcb_aqi": True,
        }

    return {
        "pm25_sub_index": pm25_sub,
        "cpcb_overall_aqi": None,
        "aqi_category": "Incomplete (<3 pollutants or no PM)" if pm25_sub is None else f"PM2.5 Sub-Index Only ({aqi_category(pm25_sub)})",
        "dominant_pollutant": "PM25 (Sub-Index)" if pm25_sub is not None else "None",
        "valid_pollutant_count": len(valid),
        "is_complete_cpcb_aqi": False,
    }


def read_cpcb_csv(
    file_path: str | Path,
    bbox: tuple[float, float, float, float] = INDIA_BBOX,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, unit-validate, and clean a CPCB ground-monitoring CSV."""
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"CPCB file not found: {p}")

    df = pd.read_csv(p)
    raw_rows = len(df)
    rename = {}
    for col in df.columns:
        cl = col.strip().lower()
        if cl in ("station", "station_name", "location", "city"):
            rename[col] = "station"
        elif cl in ("lat", "latitude"):
            rename[col] = "lat"
        elif cl in ("lon", "lng", "longitude"):
            rename[col] = "lon"
        elif cl in ("timestamp", "date", "last_update", "datetime"):
            rename[col] = "timestamp"
        elif cl in ("pm25", "pm2_5", "pm2.5"):
            rename[col] = "pm25"
        elif cl in ("pm10",):
            rename[col] = "pm10"
        elif cl in ("no2",):
            rename[col] = "no2"
        elif cl in ("so2",):
            rename[col] = "so2"
        elif cl in ("co", "co_mg_m3"):
            rename[col] = "co"
        elif cl in ("o3", "ozone"):
            rename[col] = "o3"
        elif cl in ("nh3",):
            rename[col] = "nh3"
        elif cl in ("pb", "lead"):
            rename[col] = "pb"
    df = df.rename(columns=rename)

    required = {"lat", "lon", "pm25"}
    if not required.issubset(df.columns):
        raise ValueError(f"CPCB CSV {p.name} missing required columns: {required - set(df.columns)}")

    if "station" not in df.columns:
        df["station"] = [f"Station_{i}" for i in range(len(df))]
    if "timestamp" not in df.columns:
        df["timestamp"] = pd.Timestamp.utcnow().isoformat()

    # Coerce numerics and validate physical ranges
    for col in ("lat", "lon", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3", "pb"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    lat_min, lat_max, lon_min, lon_max = bbox
    df = df.dropna(subset=["lat", "lon", "pm25", "timestamp"]).copy()
    df = df[
        (df["lat"] >= lat_min) & (df["lat"] <= lat_max) &
        (df["lon"] >= lon_min) & (df["lon"] <= lon_max) &
        (df["pm25"] >= 0.0) & (df["pm25"] <= 1000.0)
    ].copy()

    # If CO appears to be in ug/m3 (> 60), convert to mg/m3 for CPCB consistency
    co_converted = False
    if "co" in df.columns and df["co"].dropna().median() > 60:
        df["co"] = df["co"] / 1000.0
        co_converted = True

    aqi_info = df.apply(lambda r: evaluate_cpcb_aqi(r.to_dict()), axis=1, result_type="expand")
    df = pd.concat([df.reset_index(drop=True), aqi_info.reset_index(drop=True)], axis=1)
    df["source"] = "CPCB Ground Station"

    meta = {
        "file": p.name,
        "raw_rows": raw_rows,
        "valid_rows": int(len(df)),
        "dropped_rows": int(raw_rows - len(df)),
        "co_ug_to_mg_converted": co_converted,
        "complete_cpcb_aqi_rows": int(df["is_complete_cpcb_aqi"].sum()),
    }
    return df, meta


def ingest_cpcb_directory(
    directory: str | Path,
    bbox: tuple[float, float, float, float] = INDIA_BBOX,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    d = Path(directory)
    if not d.exists():
        return pd.DataFrame(), []
    files = sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() == ".csv")
    frames, metas = [], []
    for f in files:
        try:
            df, meta = read_cpcb_csv(f, bbox=bbox)
            if len(df):
                frames.append(df)
            metas.append({**meta, "status": "ok"})
        except Exception as exc:
            metas.append({"file": f.name, "status": "error", "error": str(exc)})
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return combined, metas
