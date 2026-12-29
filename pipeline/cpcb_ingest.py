"""
Task 1 — Pan-India CPCB Daily Ingestion & Coverage Report

Scans data/raw/cpcb/ (and datasets new/cpcb/ if present) for CPCB .csv and .xlsx files,
normalizes coordinates, timestamps (IST -> UTC), and units, filters to the two study
periods (2025-10-01..2025-11-30 and 2026-03-01..2026-05-31), deduplicates by (station, date),
and reports rows & unique stations per pollutant and per Indian region.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.cpcb import evaluate_cpcb_aqi, read_cpcb_csv
from pipeline.cpcb_excel import aggregate_cpcb_daily, parse_cpcb_comparison_xlsx

POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3", "nh3", "pb"]

SOURCE_PRIORITY = {
    "CPCB_CCR_Excel": 3,
    "CPCB Ground Station": 2,
    "CPCB_CSV": 2,
    "OpenAQ_v3": 1,
}


def assign_india_region(lat: float, lon: float) -> str:
    if not (np.isfinite(lat) and np.isfinite(lon)):
        return "Unknown"
    if lat >= 25.0 and lon >= 88.0:
        return "Northeast"
    if lat >= 26.0 and lon < 79.5:
        return "North / IGP"
    if 21.0 <= lat <= 26.5 and lon >= 83.0:
        return "East"
    if 16.0 <= lat < 26.0 and lon < 76.5:
        return "West"
    if 18.0 <= lat < 26.5 and 76.5 <= lon < 83.0:
        return "Central"
    if lat < 18.0:
        return "South"
    return "North / IGP"


def filter_study_periods(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["station", "date", "lat", "lon"]).copy()
    p1 = (out["date"] >= "2025-10-01") & (out["date"] <= "2025-11-30")
    p2 = (out["date"] >= "2026-03-01") & (out["date"] <= "2026-05-31")
    out = out[p1 | p2].copy()
    out["study_period"] = np.where(
        out["date"] <= "2025-11-30", "crop_burning_2025", "forest_fires_2026"
    )
    return out


def ingest_all_cpcb(
    cpcb_dir: str | Path = "data/raw/cpcb",
    extra_dir: str | Path | None = "datasets new/cpcb",
    out_csv: str | Path = "data/processed/cpcb_all_india_daily.csv",
    report_json: str | Path = "outputs/reports/cpcb_ingestion_report.json",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    dirs = [Path(cpcb_dir)]
    if extra_dir and Path(extra_dir).exists() and Path(extra_dir).resolve() != Path(cpcb_dir).resolve():
        dirs.append(Path(extra_dir))

    frames: list[pd.DataFrame] = []
    file_logs: list[dict[str, Any]] = []

    for d in dirs:
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if not f.is_file():
                continue
            ext = f.suffix.lower()
            try:
                if ext == ".xlsx":
                    hourly = parse_cpcb_comparison_xlsx(f)
                    daily = aggregate_cpcb_daily(hourly) if not hourly.empty else pd.DataFrame()
                    if not daily.empty:
                        frames.append(daily)
                    file_logs.append({"file": str(f), "type": "xlsx", "rows": int(len(daily)), "status": "ok"})
                elif ext == ".csv":
                    raw = pd.read_csv(f)
                    if "date" in raw.columns and "source" in raw.columns:
                        # Already daily-aggregated (e.g. cpcb_delhi_daily.csv or openaq_india_daily.csv)
                        df = raw.copy()
                    else:
                        df, _ = read_cpcb_csv(f)
                        df["date"] = pd.to_datetime(df["timestamp"], utc=True).dt.strftime("%Y-%m-%d")
                        df["source"] = "CPCB_CSV"
                    if not df.empty:
                        frames.append(df)
                    file_logs.append({"file": str(f), "type": "csv", "rows": int(len(df)), "status": "ok"})
            except Exception as exc:
                file_logs.append({"file": str(f), "type": ext, "rows": 0, "status": "error", "error": str(exc)})

    if not frames:
        empty_rep = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_rows": 0,
            "total_stations": 0,
            "by_region": {},
            "by_pollutant": {},
            "files": file_logs,
        }
        return pd.DataFrame(), empty_rep

    combined = pd.concat(frames, ignore_index=True)
    combined = filter_study_periods(combined)

    # Deduplicate (station, date) keeping highest-priority source
    combined["_prio"] = combined["source"].map(lambda s: SOURCE_PRIORITY.get(str(s), 0))
    combined = (
        combined.sort_values(["_prio", "station", "date"], ascending=[False, True, True])
        .drop_duplicates(subset=["station", "date"], keep="first")
        .drop(columns=["_prio"])
        .reset_index(drop=True)
    )

    # Ensure all 8 pollutant columns exist & recompute AQI flags uniformly
    for p in POLLUTANTS:
        if p not in combined.columns:
            combined[p] = np.nan
    aqi_info = combined.apply(lambda r: evaluate_cpcb_aqi(r.to_dict()), axis=1, result_type="expand")
    for col in aqi_info.columns:
        combined[col] = aqi_info[col]

    combined["region"] = [assign_india_region(float(la), float(lo)) for la, lo in zip(combined["lat"], combined["lon"])]

    by_region = {}
    for reg, grp in combined.groupby("region"):
        by_region[reg] = {
            "rows": int(len(grp)),
            "stations": int(grp["station"].nunique()),
            "sources": grp["source"].value_counts().to_dict(),
        }

    by_pollutant = {}
    for p in POLLUTANTS:
        sub = combined.dropna(subset=[p])
        by_pollutant[p] = {
            "rows": int(len(sub)),
            "stations": int(sub["station"].nunique()),
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_periods": ["2025-10-01..2025-11-30", "2026-03-01..2026-05-31"],
        "total_rows": int(len(combined)),
        "total_stations": int(combined["station"].nunique()),
        "sources": combined["source"].value_counts().to_dict(),
        "by_region": by_region,
        "by_pollutant": by_pollutant,
        "files": file_logs,
    }

    out_p = Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_p, index=False)

    rep_p = Path(report_json)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return combined, report


if __name__ == "__main__":
    df_out, rep = ingest_all_cpcb()
    print(f"Task 1 Complete — Total rows: {rep['total_rows']} | Unique stations: {rep['total_stations']}")
    print("Sources:", rep["sources"])
    print("\nBy Region:")
    for reg, info in rep["by_region"].items():
        print(f"  {reg:12s} | rows={info['rows']:4d} | stations={info['stations']:2d} | sources={info['sources']}")
    print("\nBy Pollutant:")
    for pol, info in rep["by_pollutant"].items():
        print(f"  {pol.upper():5s} | rows={info['rows']:4d} | stations={info['stations']:2d}")
