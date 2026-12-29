"""
Ingests CPCB CCR ComparisonReport_*.xlsx hourly IST files from datasets new/cpcb/,
converts IST -> UTC, enforces official CPCB daily aggregation rules:
  - >= 16 valid hourly readings per day
  - 24h mean for PM2.5, PM10, NO2, SO2
  - 8h rolling max mean for CO and O3
  - Overall CPCB AQI only when >= 3 pollutants are present incl. PM2.5 or PM10
Tags every row with source = "CPCB_CCR_Excel".
"""

from __future__ import annotations

from pathlib import Path
import openpyxl
import numpy as np
import pandas as pd

from pipeline.cpcb import evaluate_cpcb_aqi

# Official DPCC station coordinates (verified WGS84)
STATION_COORDS = {
    "Alipur, Delhi - DPCC": (28.8153, 77.1530),
    "Anand Vihar, Delhi - DPCC": (28.6476, 77.3158),
}


def parse_cpcb_comparison_xlsx(xlsx_path: str | Path) -> pd.DataFrame:
    p = Path(xlsx_path)
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    if len(rows) < 11:
        return pd.DataFrame()

    station_header = rows[8]   # e.g. (None, None, 'Alipur...', None, ..., 'Anand Vihar...')
    col_header = rows[9]       # ('From Date', 'To Date', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'OZONE', ...)

    # Map column blocks to each station
    blocks = []
    cur_station = None
    for idx in range(2, len(col_header)):
        if idx < len(station_header) and station_header[idx]:
            cur_station = str(station_header[idx]).strip()
        param = str(col_header[idx]).strip().upper() if col_header[idx] else ""
        if cur_station and param:
            blocks.append((idx, cur_station, param))

    param_map = {
        "PM2.5": "pm25",
        "PM10": "pm10",
        "NO2": "no2",
        "SO2": "so2",
        "CO": "co",
        "OZONE": "o3",
        "O3": "o3",
    }

    records = {}
    for r in rows[10:]:
        if not r or not r[0]:
            continue
        ts_ist = pd.to_datetime(r[0], errors="coerce")
        if pd.isna(ts_ist):
            continue
        ts_utc = ts_ist.tz_localize("Asia/Kolkata").tz_convert("UTC")
        for idx, st_name, param in blocks:
            key_p = param_map.get(param)
            if not key_p or idx >= len(r):
                continue
            val = pd.to_numeric(r[idx], errors="coerce")
            rec_key = (st_name, ts_utc)
            if rec_key not in records:
                lat, lon = STATION_COORDS.get(st_name, (np.nan, np.nan))
                records[rec_key] = {
                    "station": st_name,
                    "lat": lat,
                    "lon": lon,
                    "timestamp_ist": str(ts_ist),
                    "timestamp_utc": ts_utc,
                    "date": ts_ist.strftime("%Y-%m-%d"),  # CPCB daily reporting date in IST
                    "source": "CPCB_CCR_Excel",
                }
            records[rec_key][key_p] = float(val) if pd.notna(val) and val >= 0 else np.nan

    return pd.DataFrame(list(records.values()))


def aggregate_cpcb_daily(hourly_df: pd.DataFrame, min_hours: int = 16) -> pd.DataFrame:
    """
    Aggregate hourly IST observations to daily station rows using official CPCB rules:
      - At least 16 valid hours per day
      - 24h arithmetic mean for PM2.5, PM10, NO2, SO2
      - 8h rolling maximum daily mean for CO and O3
    """
    if hourly_df.empty:
        return pd.DataFrame()

    df = hourly_df.sort_values(["station", "timestamp_utc"]).copy()
    daily_rows = []

    for (station, date), grp in df.groupby(["station", "date"]):
        row = {
            "station": station,
            "date": date,
            "lat": grp["lat"].iloc[0],
            "lon": grp["lon"].iloc[0],
            "source": grp["source"].iloc[0],
            "n_hours_total": int(len(grp)),
        }

        for col in ("pm25", "pm10", "no2", "so2"):
            if col in grp.columns:
                valid = grp[col].dropna()
                row[col] = round(float(valid.mean()), 2) if len(valid) >= min_hours else np.nan
                row[f"{col}_hours"] = int(len(valid))
            else:
                row[col] = np.nan
                row[f"{col}_hours"] = 0

        for col in ("co", "o3"):
            if col in grp.columns:
                valid = grp[col].dropna()
                if len(valid) >= min_hours:
                    roll8 = grp[col].rolling(window=8, min_periods=6).mean()
                    row[col] = round(float(roll8.max()), 3)
                else:
                    row[col] = np.nan
                row[f"{col}_hours"] = int(len(valid))
            else:
                row[col] = np.nan
                row[f"{col}_hours"] = 0

        aqi_info = evaluate_cpcb_aqi(row)
        row.update(aqi_info)
        daily_rows.append(row)

    return pd.DataFrame(daily_rows)


def ingest_cpcb_excel_dir(directory: str | Path = "datasets new/cpcb") -> tuple[pd.DataFrame, pd.DataFrame]:
    d = Path(directory)
    if not d.exists():
        return pd.DataFrame(), pd.DataFrame()
    frames = [parse_cpcb_comparison_xlsx(f) for f in sorted(d.glob("*.xlsx"))]
    hourly = pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame()
    daily = aggregate_cpcb_daily(hourly) if not hourly.empty else pd.DataFrame()
    return hourly, daily
