"""
Phase 3 — Actual Sentinel-5P TROPOMI L2 HCHO Ingestion

Reads real ESA/Copernicus Sentinel-5P L2__HCHO__ NetCDF4 (.nc) files
(or pre-exported GEE CSVs), extracts:
  - tropospheric HCHO vertical column (preserving original mol/m^2 units)
  - latitude, longitude
  - qa_value (filtering qa_value >= 0.5 per ESA TROPOMI ATBD)
  - observation timestamps

Never treats overpass metadata or NASA GIBS images as numerical HCHO values.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

INDIA_BBOX = (6.0, 38.0, 66.0, 98.0)


def _parse_s5p_time_from_filename(name: str) -> str:
    m = re.search(r"(\d{8}T\d{6})", name)
    if m:
        try:
            dt = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
            return dt.replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            pass
    return datetime.now(timezone.utc).isoformat()


def read_sentinel5p_file(
    file_path: str | Path,
    qa_min: float = 0.5,
    bbox: tuple[float, float, float, float] = INDIA_BBOX,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Read an actual Sentinel-5P TROPOMI L2__HCHO__ NetCDF4 (.nc) or GEE CSV file.
    Preserves original mol/m^2 units (and also computes molecules/cm^2 * 1e15 for reference).
    """
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"Sentinel-5P file not found: {p}")

    ext = p.suffix.lower()
    ts_iso = _parse_s5p_time_from_filename(p.name)

    if ext == ".csv":
        df = pd.read_csv(p)
        rename = {}
        for col in df.columns:
            cl = col.strip().lower()
            if cl in ("hcho", "tropospheric_hcho_column_number_density", "formaldehyde_tropospheric_vertical_column"):
                rename[col] = "hcho_mol_m2"
            elif cl in ("lat", "latitude"):
                rename[col] = "lat"
            elif cl in ("lon", "longitude"):
                rename[col] = "lon"
            elif cl in ("qa_value", "qa"):
                rename[col] = "qa_value"
            elif cl in ("timestamp", "date", "time_utc"):
                rename[col] = "timestamp"
        df = df.rename(columns=rename)
        if not {"lat", "lon", "hcho_mol_m2"}.issubset(df.columns):
            raise ValueError(f"Sentinel-5P CSV {p.name} missing lat/lon/HCHO columns.")
        if "qa_value" not in df.columns:
            df["qa_value"] = 1.0
        if "timestamp" not in df.columns:
            df["timestamp"] = ts_iso
        raw_count = len(df)
        units = "mol/m^2"
    elif ext in (".nc", ".nc4"):
        import netCDF4
        with netCDF4.Dataset(p, "r") as ds:
            prod = ds.groups["PRODUCT"] if "PRODUCT" in ds.groups else ds
            var_names = set(prod.variables.keys())

            hcho_key = next(
                (k for k in (
                    "formaldehyde_tropospheric_vertical_column",
                    "tropospheric_HCHO_column_number_density",
                    "HCHO",
                ) if k in var_names),
                None,
            )
            if hcho_key is None or "latitude" not in var_names or "longitude" not in var_names:
                raise ValueError(f"NetCDF4 {p.name} missing TROPOMI HCHO/latitude/longitude variables.")

            hcho_var = prod.variables[hcho_key]
            units = getattr(hcho_var, "units", "mol m-2")
            hcho = np.ma.filled(np.ma.array(hcho_var[:], dtype=np.float64), np.nan)
            lat = np.ma.filled(np.ma.array(prod.variables["latitude"][:], dtype=np.float64), np.nan)
            lon = np.ma.filled(np.ma.array(prod.variables["longitude"][:], dtype=np.float64), np.nan)
            if "qa_value" in var_names:
                qa = np.ma.filled(np.ma.array(prod.variables["qa_value"][:], dtype=np.float64), np.nan)
            else:
                qa = np.ones_like(hcho)

            if hcho.ndim == 3 and hcho.shape[0] == 1:
                hcho, lat, lon, qa = hcho[0], lat[0], lon[0], qa[0]
            if lat.ndim == 1 and lon.ndim == 1 and hcho.ndim == 2:
                lon, lat = np.meshgrid(lon, lat)

            raw_count = int(hcho.size)
            df = pd.DataFrame({
                "lat": lat.ravel(),
                "lon": lon.ravel(),
                "hcho_mol_m2": hcho.ravel(),
                "qa_value": qa.ravel(),
                "timestamp": ts_iso,
            })
    else:
        raise ValueError(f"Unsupported Sentinel-5P file format: {ext}")

    lat_min, lat_max, lon_min, lon_max = bbox
    df = df.dropna(subset=["lat", "lon", "hcho_mol_m2", "qa_value"]).copy()
    df = df[
        (df["lat"] >= lat_min) & (df["lat"] <= lat_max) &
        (df["lon"] >= lon_min) & (df["lon"] <= lon_max) &
        (df["qa_value"] >= qa_min) &
        (df["hcho_mol_m2"] > -0.01) & (df["hcho_mol_m2"] < 0.05)
    ].copy()

    # Preserve original mol/m^2 AND provide 10^15 molecules/cm^2 conversion (1 mol/m^2 = 6.02214e19 molec/cm^2)
    df["hcho_1e15_molec_cm2"] = df["hcho_mol_m2"] * 6.02214e4
    df["unit"] = units
    df["source"] = "Sentinel-5P TROPOMI L2"
    df["file"] = p.name

    meta = {
        "file": p.name,
        "format": ext,
        "timestamp_utc": ts_iso,
        "raw_pixels": raw_count,
        "qa_filtered_pixels": int(len(df)),
        "qa_threshold": qa_min,
        "units": units,
        "source": "Sentinel-5P TROPOMI L2",
    }
    return df.reset_index(drop=True), meta


def detect_s5p_hcho_hotspots(
    df: pd.DataFrame,
    z_threshold: float = 2.0,
) -> pd.DataFrame:
    """
    Detect statistically significant HCHO hotspots using regional mean + z_threshold * std
    on actual Sentinel-5P mol/m^2 observations.
    """
    if df.empty:
        return df.copy()
    out = df.copy()
    mean_val = float(out["hcho_mol_m2"].mean())
    std_val = float(out["hcho_mol_m2"].std(ddof=0))
    std_safe = max(std_val, 1e-6)
    out["baseline_mean_mol_m2"] = mean_val
    out["hcho_zscore"] = (out["hcho_mol_m2"] - mean_val) / std_safe
    out["is_hotspot"] = (out["hcho_zscore"] >= z_threshold).astype(int)
    return out


def ingest_sentinel5p_directory(
    directory: str | Path,
    qa_min: float = 0.5,
    bbox: tuple[float, float, float, float] = INDIA_BBOX,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    d = Path(directory)
    if not d.exists():
        return pd.DataFrame(), []
    files = sorted(
        f for f in d.iterdir()
        if f.is_file() and f.suffix.lower() in (".nc", ".nc4", ".csv")
    )
    frames, metas = [], []
    for f in files:
        try:
            df, meta = read_sentinel5p_file(f, qa_min=qa_min, bbox=bbox)
            if len(df):
                frames.append(df)
            metas.append({**meta, "status": "ok"})
        except Exception as exc:
            metas.append({"file": f.name, "status": "error", "error": str(exc)})
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(combined):
        combined = detect_s5p_hcho_hotspots(combined)
    return combined, metas
