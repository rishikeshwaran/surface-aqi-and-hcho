"""
Phase 8 — HCHO Hotspot & NASA FIRMS Fire Correlation Analysis

Integrates actual Sentinel-5P TROPOMI HCHO (mol/m^2) — or clearly labeled CAMS HCHO
when Sentinel-5P files are absent — with NASA FIRMS fire counts, FRP (MW), and wind.
Explicitly distinguishes statistical correlation from causal proof.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def analyze_hcho_and_fires(
    hcho_df: pd.DataFrame,
    fires_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    out_path: str | Path = "outputs/reports/hcho_fire_analysis.json",
    z_threshold: float = 2.0,
) -> dict[str, Any]:
    if hcho_df.empty:
        payload = {
            "available": False,
            "reason": "No HCHO observations supplied.",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    df = hcho_df.copy()
    val_col = "hcho_mol_m2" if "hcho_mol_m2" in df.columns else "hcho"
    unit = "mol/m^2" if val_col == "hcho_mol_m2" else "ug/m^3"
    source_label = str(df["source"].iloc[0]) if "source" in df.columns else "Unknown HCHO"

    df["date"] = pd.to_datetime(df["timestamp"] if "timestamp" in df.columns else df["date"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date", val_col]).copy()

    # Baseline across available period
    baseline_mean = float(df[val_col].mean())
    baseline_std = max(float(df[val_col].std(ddof=0)), 1e-6)
    df["zscore"] = (df[val_col] - baseline_mean) / baseline_std
    df["is_hotspot"] = (df["zscore"] >= z_threshold).astype(int)

    daily_hcho = df.groupby("date", as_index=False).agg(
        mean_hcho=(val_col, "mean"),
        hotspots=("is_hotspot", "sum"),
        cells=(val_col, "count"),
    )

    if not fires_df.empty:
        f = fires_df.copy()
        dcol = "date" if "date" in f.columns else "acq_date"
        f["date"] = pd.to_datetime(f[dcol], errors="coerce").dt.strftime("%Y-%m-%d")
        f["frp"] = pd.to_numeric(f.get("frp", 0.0), errors="coerce").fillna(0.0)
        daily_f = f.groupby("date", as_index=False).agg(fires=("date", "count"), total_frp_mw=("frp", "sum"))
        merged = pd.merge(daily_hcho, daily_f, on="date", how="left").fillna({"fires": 0, "total_frp_mw": 0.0})
    else:
        merged = daily_hcho.copy()
        merged["fires"] = 0
        merged["total_frp_mw"] = 0.0

    merged = merged.sort_values("date").reset_index(drop=True)

    # Lagged Pearson correlations (0 to 3 days)
    lag_corrs = []
    for lag in (0, 1, 2, 3):
        if len(merged) - lag >= 3:
            x = merged["fires"].iloc[: len(merged) - lag].to_numpy(dtype=np.float64)
            y = merged["mean_hcho"].iloc[lag:].to_numpy(dtype=np.float64)
            r = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else 0.0
            lag_corrs.append({"lag_days": lag, "pearson_r_fires_vs_hcho": round(r, 3), "n_days": int(len(x))})
        else:
            lag_corrs.append({"lag_days": lag, "pearson_r_fires_vs_hcho": None, "n_days": int(max(0, len(merged) - lag))})

    wind_summary = None
    if weather_df is not None and not weather_df.empty and "wind_speed_ms" in weather_df.columns:
        wind_summary = {
            "mean_wind_speed_ms": round(float(weather_df["wind_speed_ms"].mean()), 2),
            "mean_wind_dir_deg": round(float(weather_df["wind_dir_deg"].mean()), 1) if "wind_dir_deg" in weather_df.columns else None,
        }

    payload = {
        "available": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hcho_source": source_label,
        "units": unit,
        "baseline": {"mean": round(baseline_mean, 6), "std": round(baseline_std, 6), "z_threshold": z_threshold},
        "total_observations": int(len(df)),
        "total_hotspots_flagged": int(df["is_hotspot"].sum()),
        "wind_context": wind_summary,
        "lag_correlations": lag_corrs,
        "daily_series": merged.to_dict(orient="records"),
        "scientific_caveats": [
            "Statistical correlation (Pearson r) between fire counts and HCHO anomalies does NOT prove direct causation without atmospheric transport modeling (e.g. HYSPLIT back-trajectories) and chemical lifetime accounting.",
            "Urban/industrial VOC emissions and biogenic isoprene oxidation also elevate HCHO independently of biomass burning.",
            "Cloud cover and satellite overpass timing can cause missed fire or HCHO detections.",
        ],
    }

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
