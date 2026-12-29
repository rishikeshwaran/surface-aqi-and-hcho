"""
Downloads and extracts ERA5 Single Levels reanalysis over India from Copernicus CDS
using ~/.cdsapirc for both study periods:
  - 2025-10-01 to 2025-11-30
  - 2026-03-01 to 2026-05-31
Variables: 2m temp, 2m dewpoint, 10m u/v wind, surface pressure,
           boundary_layer_height (PBLH), total_cloud_cover, total_precipitation.
Handles new CDS ZIP-wrapped NetCDF4 responses (instant + accum files).
"""

from __future__ import annotations

import zipfile
from pathlib import Path
import cdsapi
import netCDF4
import numpy as np
import pandas as pd


ERA5_VARS = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_pressure",
    "boundary_layer_height",
    "total_cloud_cover",
    "total_precipitation",
]


def download_era5_month(year: str, month: str, out_path: Path) -> Path:
    if out_path.exists() and out_path.stat().st_size > 10000:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    req = {
        "product_type": ["reanalysis"],
        "variable": ERA5_VARS,
        "year": [year],
        "month": [month],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": ["06:00", "09:00"],  # ~11:30 - 14:30 IST (INSAT/TROPOMI overpass window)
        "data_format": "netcdf",
        "area": [36.0, 68.0, 8.0, 95.0],
    }
    client.retrieve("reanalysis-era5-single-levels", req, str(out_path))
    return out_path


def _extract_nc_files(path: Path) -> list[Path]:
    if zipfile.is_zipfile(path):
        extract_dir = path.parent / f"{path.stem}_extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as zf:
            zf.extractall(extract_dir)
        return sorted(extract_dir.glob("*.nc"))
    return [path]


def era5_nc_to_daily_df(nc_or_zip_path: Path) -> pd.DataFrame:
    nc_files = _extract_nc_files(nc_or_zip_path)
    if not nc_files:
        return pd.DataFrame()

    merged_daily: dict[tuple[str, float, float], dict] = {}
    step = 2  # ~0.5 deg grid across India

    for nc_file in nc_files:
        with netCDF4.Dataset(nc_file, "r") as ds:
            lat = np.array(ds.variables["latitude"][::step], dtype=np.float64)
            lon = np.array(ds.variables["longitude"][::step], dtype=np.float64)
            lon_g, lat_g = np.meshgrid(lon, lat)
            time_var = ds.variables["valid_time"] if "valid_time" in ds.variables else ds.variables["time"]
            times = netCDF4.num2date(time_var[:], units=time_var.units)
            dates = [t.strftime("%Y-%m-%d") for t in times]

            vars_present = {}
            for vname in ("t2m", "d2m", "u10", "v10", "sp", "blh", "tcc", "tp"):
                if vname in ds.variables:
                    vars_present[vname] = np.ma.filled(
                        np.ma.array(ds.variables[vname][:, ::step, ::step], dtype=np.float64), np.nan
                    )

            unique_dates = sorted(set(dates))
            lats_flat = np.round(lat_g.ravel(), 2)
            lons_flat = np.round(lon_g.ravel(), 2)

            for d in unique_dates:
                idx = [i for i, x in enumerate(dates) if x == d]
                means = {k: np.nanmean(arr[idx], axis=0).ravel() for k, arr in vars_present.items()}

                for p_i in range(len(lats_flat)):
                    key = (d, float(lats_flat[p_i]), float(lons_flat[p_i]))
                    rec = merged_daily.setdefault(key, {
                        "date": d,
                        "lat": float(lats_flat[p_i]),
                        "lon": float(lons_flat[p_i]),
                        "source": "ERA5_CDS",
                    })
                    if "t2m" in means and "d2m" in means:
                        tc = means["t2m"][p_i] - 273.15
                        dc = means["d2m"][p_i] - 273.15
                        rh = 100.0 * np.exp((17.625 * dc) / (243.04 + dc)) / np.exp((17.625 * tc) / (243.04 + tc))
                        rec["temp_c"] = round(float(tc), 2)
                        rec["rh_pct"] = round(float(np.clip(rh, 0, 100)), 1)
                    if "u10" in means and "v10" in means:
                        u, v = means["u10"][p_i], means["v10"][p_i]
                        rec["wind_speed_ms"] = round(float(np.sqrt(u ** 2 + v ** 2)), 2)
                        rec["wind_dir_deg"] = round(float((np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0), 1)
                    if "sp" in means:
                        rec["pressure_hpa"] = round(float(means["sp"][p_i] / 100.0), 1)
                    if "blh" in means:
                        rec["pblh_m"] = round(float(means["blh"][p_i]), 1)
                    if "tcc" in means:
                        rec["cloud_cover_pct"] = round(float(means["tcc"][p_i] * 100.0), 1)
                    if "tp" in means:
                        rec["precip_mm"] = round(float(means["tp"][p_i] * 1000.0), 3)

    return pd.DataFrame(list(merged_daily.values()))
