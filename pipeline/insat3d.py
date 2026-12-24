"""
Phase 2 — Actual INSAT-3D / INSAT-3DR AOD Ingestion (MOSDAC)

Supports real MOSDAC satellite file formats:
  - HDF5 (.h5, .he5) — e.g. 3DIMG_*_L2B_AOD.h5 / 3RIMG_*_L2B_AOD.h5
  - NetCDF4 (.nc, .nc4)
  - Pre-extracted CSV (.csv)

Extracts AOD, latitude, longitude, observation timestamp, and quality flags
without fabricating satellite observations.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

INDIA_BBOX = (6.0, 38.0, 66.0, 98.0)  # lat_min, lat_max, lon_min, lon_max

AOD_CANDIDATES = [
    "AOD", "Aerosol_Optical_Depth", "Optical_Depth_Land_And_Ocean",
    "AOD_550", "AOD550", "aod", "aod_550",
]
LAT_CANDIDATES = ["Latitude", "latitude", "lat", "LAT"]
LON_CANDIDATES = ["Longitude", "longitude", "lon", "LON"]
QA_CANDIDATES = ["QA", "Quality_Flag", "AOD_QA", "qa_flag", "quality_flag", "QC_Flag"]


def _infer_timestamp_from_filename(name: str) -> str:
    """Parse MOSDAC filename timestamps such as 3DIMG_15NOV2023_0630_L2B_AOD.h5."""
    m = re.search(r"(\d{2}[A-Z]{3}\d{4})[_-](\d{4})", name.upper())
    if m:
        try:
            dt = datetime.strptime(f"{m.group(1)}_{m.group(2)}", "%d%b%Y_%H%M")
            return dt.replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            pass
    m2 = re.search(r"(\d{4})(\d{2})(\d{2})[T_]?(\d{2})(\d{2})", name)
    if m2:
        try:
            dt = datetime(
                int(m2.group(1)), int(m2.group(2)), int(m2.group(3)),
                int(m2.group(4)), int(m2.group(5)), tzinfo=timezone.utc,
            )
            return dt.isoformat()
        except ValueError:
            pass
    return datetime.now(timezone.utc).isoformat()


def _walk_hdf5_datasets(group, prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, item in group.items():
        full = f"{prefix}/{k}" if prefix else k
        if hasattr(item, "keys"):
            out.update(_walk_hdf5_datasets(item, full))
        else:
            out[full] = item
    return out


def _pick_dataset(ds_map: dict[str, Any], candidates: list[str]):
    # Exact basename match first, then case-insensitive substring
    by_base = {k.split("/")[-1]: k for k in ds_map}
    for c in candidates:
        if c in by_base:
            return ds_map[by_base[c]], by_base[c]
    for c in candidates:
        cl = c.lower()
        for full_name, ds in ds_map.items():
            if full_name.split("/")[-1].lower() == cl:
                return ds, full_name
    return None, None


def _apply_scale_and_fill(arr: np.ndarray, attrs: dict[str, Any]) -> np.ndarray:
    data = np.array(arr, dtype=np.float64)
    for fill_key in ("_FillValue", "fill_value", "missing_value"):
        if fill_key in attrs:
            fv = attrs[fill_key]
            if isinstance(fv, (np.ndarray, list, tuple)):
                fv = fv[0]
            try:
                data[data == float(fv)] = np.nan
            except (TypeError, ValueError):
                pass
    scale = float(attrs.get("scale_factor", 1.0)) if "scale_factor" in attrs else 1.0
    offset = float(attrs.get("add_offset", 0.0)) if "add_offset" in attrs else 0.0
    if scale != 1.0 or offset != 0.0:
        data = data * scale + offset
    return data


def read_insat3d_file(
    file_path: str | Path,
    bbox: tuple[float, float, float, float] = INDIA_BBOX,
    max_aod: float = 5.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Read a single INSAT-3D / INSAT-3DR AOD file (.h5, .he5, .nc, .nc4, or .csv).
    Returns (DataFrame, metadata_dict).
    """
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"INSAT-3D file not found: {p}")

    ext = p.suffix.lower()
    ts_iso = _infer_timestamp_from_filename(p.name)

    if ext == ".csv":
        df = pd.read_csv(p)
        rename = {}
        for col in df.columns:
            cl = col.strip().lower()
            if cl in ("aod", "aod_550", "insat_aod"):
                rename[col] = "insat_aod"
            elif cl in ("lat", "latitude"):
                rename[col] = "lat"
            elif cl in ("lon", "longitude"):
                rename[col] = "lon"
            elif cl in ("qa", "quality_flag", "qa_flag"):
                rename[col] = "qa_flag"
            elif cl in ("timestamp", "date", "obs_time"):
                rename[col] = "timestamp"
        df = df.rename(columns=rename)
        if not {"lat", "lon", "insat_aod"}.issubset(df.columns):
            raise ValueError(f"CSV {p.name} missing required columns (lat, lon, aod).")
        if "timestamp" not in df.columns:
            df["timestamp"] = ts_iso
        if "qa_flag" not in df.columns:
            df["qa_flag"] = 0
        raw_count = len(df)
    elif ext in (".h5", ".he5", ".hdf5"):
        import h5py
        with h5py.File(p, "r") as f:
            ds_map = _walk_hdf5_datasets(f)
            aod_ds, aod_name = _pick_dataset(ds_map, AOD_CANDIDATES)
            lat_ds, _ = _pick_dataset(ds_map, LAT_CANDIDATES)
            lon_ds, _ = _pick_dataset(ds_map, LON_CANDIDATES)
            qa_ds, _ = _pick_dataset(ds_map, QA_CANDIDATES)
            if aod_ds is None or lat_ds is None or lon_ds is None:
                raise ValueError(f"HDF5 {p.name} missing AOD/Latitude/Longitude datasets (found: {list(ds_map.keys())[:10]})")

            aod = _apply_scale_and_fill(aod_ds[()], dict(aod_ds.attrs))
            lat = _apply_scale_and_fill(lat_ds[()], dict(lat_ds.attrs))
            lon = _apply_scale_and_fill(lon_ds[()], dict(lon_ds.attrs))
            if qa_ds is not None:
                qa = np.array(qa_ds[()], dtype=np.float64)
            else:
                qa = np.zeros_like(aod)

            # Handle 1D lat/lon axes vs 2D swath grids
            if lat.ndim == 1 and lon.ndim == 1 and aod.ndim == 2 and aod.shape == (len(lat), len(lon)):
                lon, lat = np.meshgrid(lon, lat)

            raw_count = int(aod.size)
            df = pd.DataFrame({
                "lat": lat.ravel(),
                "lon": lon.ravel(),
                "insat_aod": aod.ravel(),
                "qa_flag": qa.ravel(),
                "timestamp": ts_iso,
            })
    elif ext in (".nc", ".nc4"):
        import netCDF4
        with netCDF4.Dataset(p, "r") as ds:
            var_map = {k: ds.variables[k] for k in ds.variables}
            aod_v, _ = _pick_dataset(var_map, AOD_CANDIDATES)
            lat_v, _ = _pick_dataset(var_map, LAT_CANDIDATES)
            lon_v, _ = _pick_dataset(var_map, LON_CANDIDATES)
            qa_v, _ = _pick_dataset(var_map, QA_CANDIDATES)
            if aod_v is None or lat_v is None or lon_v is None:
                raise ValueError(f"NetCDF4 {p.name} missing AOD/lat/lon variables.")
            aod = np.ma.filled(np.ma.array(aod_v[:], dtype=np.float64), np.nan)
            lat = np.ma.filled(np.ma.array(lat_v[:], dtype=np.float64), np.nan)
            lon = np.ma.filled(np.ma.array(lon_v[:], dtype=np.float64), np.nan)
            qa = np.ma.filled(np.ma.array(qa_v[:], dtype=np.float64), 0.0) if qa_v is not None else np.zeros_like(aod)
            if aod.ndim == 3 and aod.shape[0] == 1:
                aod = aod[0]
                qa = qa[0] if qa.ndim == 3 else qa
            if lat.ndim == 1 and lon.ndim == 1 and aod.ndim == 2:
                lon, lat = np.meshgrid(lon, lat)
            raw_count = int(aod.size)
            df = pd.DataFrame({
                "lat": lat.ravel(),
                "lon": lon.ravel(),
                "insat_aod": aod.ravel(),
                "qa_flag": qa.ravel(),
                "timestamp": ts_iso,
            })
    else:
        raise ValueError(f"Unsupported INSAT-3D file format: {ext}")

    # Physical & quality filtering
    lat_min, lat_max, lon_min, lon_max = bbox
    df = df.dropna(subset=["lat", "lon", "insat_aod"]).copy()
    df = df[
        (df["lat"] >= lat_min) & (df["lat"] <= lat_max) &
        (df["lon"] >= lon_min) & (df["lon"] <= lon_max) &
        (df["insat_aod"] >= 0.0) & (df["insat_aod"] <= max_aod)
    ]
    # Keep good/nominal quality flags (0 or 1 typically best in MOSDAC L2B, reject negative/high flags > 1 if QA present)
    df = df[(df["qa_flag"] >= 0) & (df["qa_flag"] <= 1)].copy()
    df["source"] = "INSAT-3D (MOSDAC)"
    df["unit"] = "dimensionless (550nm)"
    df["file"] = p.name

    meta = {
        "file": p.name,
        "format": ext,
        "timestamp_utc": ts_iso,
        "raw_pixels": raw_count,
        "valid_india_pixels": int(len(df)),
        "source": "INSAT-3D (MOSDAC)",
    }
    return df.reset_index(drop=True), meta


def ingest_insat3d_directory(
    directory: str | Path,
    bbox: tuple[float, float, float, float] = INDIA_BBOX,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Ingest all INSAT-3D files (.h5, .he5, .nc, .nc4, .csv) from a directory."""
    d = Path(directory)
    if not d.exists():
        return pd.DataFrame(), []
    files = sorted(
        f for f in d.iterdir()
        if f.is_file() and f.suffix.lower() in (".h5", ".he5", ".hdf5", ".nc", ".nc4", ".csv")
    )
    frames, metas = [], []
    for f in files:
        try:
            df, meta = read_insat3d_file(f, bbox=bbox)
            if len(df):
                frames.append(df)
            metas.append({**meta, "status": "ok"})
        except Exception as exc:
            metas.append({"file": f.name, "status": "error", "error": str(exc)})
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return combined, metas
