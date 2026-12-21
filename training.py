"""
SkyAQI — Reproducible Live & Offline Training Pipeline

Modes:
  1. Live fetch + train (default, zero manual CSV setup needed):
       python training.py --fetch-live --scope punjab
     Fetches real satellite-derived air quality (Open-Meteo CAMS), real PBLH
     and meteorology (Open-Meteo Weather), and real active fires (NASA FIRMS
     NOAA-20/NOAA-21 VIIRS + MODIS South Asia 7d feeds).

  2. Offline CSV mode (original workflow, now safely parameterized):
       python training.py --data-dir ./raw_data

Exports:
  - public/data/aqi_predictions.csv
  - public/data/hcho_hotspots.csv
  - public/data/fires.csv
  - public/data/model_metrics.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "public" / "data"

SCOPES = {
    "punjab": {
        "bounds": (29.5, 32.6, 73.8, 77.0),
        "rows": 6,
        "cols": 6,
    },
    "nw-india": {
        "bounds": (27.5, 33.4, 72.5, 78.4),
        "rows": 7,
        "cols": 7,
    },
    "tamil-nadu": {
        "bounds": (8.1, 13.55, 76.25, 80.35),
        "rows": 7,
        "cols": 6,
    },
    "all-india": {
        "bounds": (8.0, 34.5, 68.5, 92.5),
        "rows": 7,
        "cols": 7,
    },
}

FIRMS_URLS = {
    "N20": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_Asia_7d.csv",
    "N21": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_South_Asia_7d.csv",
    "MODIS": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_South_Asia_7d.csv",
}


def pm25_to_aqi(pm: float) -> int:
    breakpoints = [
        (0, 30, 0, 50),
        (30, 60, 51, 100),
        (60, 90, 101, 200),
        (90, 120, 201, 300),
        (120, 250, 301, 400),
        (250, 380, 401, 500),
    ]
    for lo, hi, alo, ahi in breakpoints:
        if lo <= pm <= hi:
            return round((ahi - alo) / (hi - lo) * (pm - lo) + alo)
    return 500 if pm > 380 else 0


def http_get_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "SkyAQI-Trainer/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_live_datasets(scope_name: str):
    import numpy as np
    import pandas as pd

    cfg = SCOPES[scope_name]
    lat_min, lat_max, lon_min, lon_max = cfg["bounds"]
    lats = np.linspace(lat_min, lat_max, cfg["rows"])
    lons = np.linspace(lon_min, lon_max, cfg["cols"])
    pts = [(round(float(la), 2), round(float(lo), 2)) for la in lats for lo in lons]

    lat_s = ",".join(str(p[0]) for p in pts)
    lon_s = ",".join(str(p[1]) for p in pts)

    print(f"[1] Fetching live Open-Meteo CAMS + Weather ({len(pts)} grid cells, 7-day history)...")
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
        ah = aq["hourly"]
        wh = wx["hourly"]
        for t_idx, ts in enumerate(ah["time"]):
            if ts[:13] > now_iso:
                continue
            pm25 = ah["pm2_5"][t_idx]
            aod = ah["aerosol_optical_depth"][t_idx]
            pblh = wh["boundary_layer_height"][t_idx]
            if pm25 is None or aod is None or pblh is None:
                continue
            spd_ms = (wh["wind_speed_10m"][t_idx] or 0.0) / 3.6
            rad = math.radians(wh["wind_direction_10m"][t_idx] or 0.0)
            rows.append({
                "lat": lat,
                "lon": lon,
                "timestamp": ts,
                "date": ts[:10],
                "pm25": float(pm25),
                "aod": float(aod),
                "no2": float(ah["nitrogen_dioxide"][t_idx] or 0.0),
                "co": float(ah["carbon_monoxide"][t_idx] or 0.0) / 1000.0,
                "hcho": float(ah["formaldehyde"][t_idx] or 0.0),
                "temp": float(wh["temperature_2m"][t_idx] or 20.0),
                "humidity": float(wh["relative_humidity_2m"][t_idx] or 50.0),
                "precipitation": float(wh["precipitation"][t_idx] or 0.0),
                "cloud_cover": float(wh["cloud_cover"][t_idx] or 0.0),
                "wind_speed": spd_ms,
                "u_wind": -spd_ms * math.sin(rad),
                "v_wind": -spd_ms * math.cos(rad),
                "pressure": float(wh["surface_pressure"][t_idx] or 1000.0),
                "pblh_m": float(pblh),
            })

    df = pd.DataFrame(rows)
    print(f"    Collected {len(df)} paired hourly observations.")

    print("[2] Fetching live NASA FIRMS active fire feeds...")
    fire_rows = []
    for src, url in FIRMS_URLS.items():
        try:
            text = http_get_text(url)
            reader = csv.DictReader(io.StringIO(text))
            kept = 0
            for r in reader:
                la = float(r["latitude"])
                lo = float(r["longitude"])
                if lat_min <= la <= lat_max and lon_min <= lo <= lon_max:
                    fire_rows.append({
                        "lat": round(la, 4),
                        "lon": round(lo, 4),
                        "date": r["acq_date"],
                        "source": src,
                        "frp": r.get("frp", ""),
                        "confidence": r.get("confidence", ""),
                    })
                    kept += 1
            print(f"    {src}: {kept} detections in {scope_name}")
        except Exception as exc:
            print(f"    {src}: skipped ({exc})")

    return df, pd.DataFrame(fire_rows)


def train_and_export(df, fires_df, scope_name: str):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split

    try:
        import xgboost as xgb
        make_model = lambda: xgb.XGBRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
        )
        algo_name = "XGBoost Regressor"
    except ImportError:
        from sklearn.ensemble import RandomForestRegressor
        make_model = lambda: RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
        algo_name = "RandomForest Regressor (install xgboost for XGBoost)"

    df = df.copy()
    df["pblh_km"] = (df["pblh_m"] / 1000.0).clip(lower=0.15)
    df["physics_term"] = df["aod"] / df["pblh_km"]
    ts = pd.to_datetime(df["timestamp"])
    df["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24.0)

    y = df["pm25"]
    idx_train, idx_test = train_test_split(df.index, test_size=0.2, random_state=42)

    def eval_subset(cols):
        m = make_model()
        m.fit(df.loc[idx_train, cols], y.loc[idx_train])
        pred = m.predict(df.loc[idx_test, cols])
        rmse = float(np.sqrt(mean_squared_error(y.loc[idx_test], pred)))
        mae = float(mean_absolute_error(y.loc[idx_test], pred))
        r2 = float(r2_score(y.loc[idx_test], pred))
        r = float(np.corrcoef(y.loc[idx_test], pred)[0, 1])
        return m, {"r": round(r, 3), "r2": round(r2, 3), "rmse": round(rmse, 2), "mae": round(mae, 2)}

    _, raw_m = eval_subset(["aod"])
    _, pblh_m = eval_subset(["physics_term"])
    full_cols = ["aod", "physics_term", "pblh_m", "hcho", "no2", "co", "temp", "humidity", "precipitation", "cloud_cover", "wind_speed", "pressure", "hour_sin", "hour_cos"]
    full_cols = [c for c in full_cols if c in df.columns]
    full_model, full_m = eval_subset(full_cols)

    print(f"\n[3] Validation ({algo_name}, n={len(df)}):")
    print(f"    Raw AOD only:       R={raw_m['r']}  R2={raw_m['r2']}  RMSE={raw_m['rmse']}  MAE={raw_m['mae']}")
    print(f"    PBLH-corrected AOD: R={pblh_m['r']}  R2={pblh_m['r2']}  RMSE={pblh_m['rmse']}  MAE={pblh_m['mae']}")
    print(f"    Full features:      R={full_m['r']}  R2={full_m['r2']}  RMSE={full_m['rmse']}  MAE={full_m['mae']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Latest cell predictions
    latest = df.sort_values("timestamp").groupby(["lat", "lon"], as_index=False).tail(1).copy()
    latest["predicted_pm25"] = full_model.predict(latest[full_cols])
    latest["predicted_aqi"] = latest["predicted_pm25"].apply(pm25_to_aqi)
    latest["confidence"] = np.where((latest["pblh_m"] < 120) | (latest["aod"] > 1.2), "medium", "high")
    latest[["lat", "lon", "predicted_aqi", "confidence"]].to_csv(OUT_DIR / "aqi_predictions.csv", index=False)

    # HCHO daily z-score hotspots
    hcho = df.groupby(["lat", "lon", "date"], as_index=False)["hcho"].mean()
    base = hcho.groupby(["lat", "lon"])["hcho"].agg(baseline="mean", std="std").reset_index()
    hcho = hcho.merge(base, on=["lat", "lon"])
    hcho["hcho_anomaly"] = (hcho["hcho"] - hcho["baseline"]) / hcho["std"].fillna(0.4).clip(lower=0.4)
    hcho["is_hotspot"] = ((hcho["hcho_anomaly"] >= 1.15) & (hcho["hcho"] >= 5.0)).astype(int)
    hcho[["lat", "lon", "date", "hcho_anomaly", "is_hotspot"]].round(3).to_csv(OUT_DIR / "hcho_hotspots.csv", index=False)

    # Fires
    if len(fires_df):
        fires_df[["lat", "lon", "date", "source", "frp", "confidence"]].to_csv(OUT_DIR / "fires.csv", index=False)

    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": scope_name,
        "algorithm": algo_name,
        "sample_count": int(len(df)),
        "models": {
            "raw_aod": raw_m,
            "pblh_corrected_aod": pblh_m,
            "full_multivariate": full_m,
        },
        "features": full_cols,
    }
    (OUT_DIR / "model_metrics.json").write_text(json.dumps(metrics_payload, indent=2))
    print(f"\n[4] Exported live CSVs and model_metrics.json to {OUT_DIR}")


def load_offline_datasets(data_dir: str):
    import pandas as pd

    d = Path(data_dir)
    sat = pd.read_csv(d / "Punjab_STATION_daily_features.csv")
    cpcb = pd.read_csv(d / "cpcb_punjab_pm25.csv")
    fires = pd.read_csv(d / "Punjab_FIRMS_fires.csv")
    sat["date"] = pd.to_datetime(sat["date"]).dt.strftime("%Y-%m-%d")
    cpcb["date"] = pd.to_datetime(cpcb["date"]).dt.strftime("%Y-%m-%d")
    df = pd.merge(sat, cpcb, on=["station", "date"], how="inner").rename(columns={
        "AOD": "aod",
        "NO2": "no2",
        "CO": "co",
        "temperature_2m": "temp",
        "surface_pressure": "pressure",
    })
    df["timestamp"] = df["date"]
    if "pblh_m" not in df.columns:
        df["pblh_m"] = 600.0
    if "hcho" not in df.columns:
        df["hcho"] = 0.0
    if "humidity" not in df.columns:
        df["humidity"] = 50.0
    if "wind_speed" not in df.columns:
        df["wind_speed"] = 2.0
    return df, fires


def main():
    parser = argparse.ArgumentParser(description="SkyAQI Live/Offline Training Pipeline")
    parser.add_argument("--fetch-live", action="store_true", help="Fetch live Open-Meteo + NASA FIRMS data")
    parser.add_argument("--scope", choices=list(SCOPES.keys()), default="punjab")
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR", ""), help="Offline CSV directory")
    args = parser.parse_args()

    print("=" * 55)
    print("SkyAQI — Model Training & Evaluation")
    print("=" * 55)

    if args.fetch_live or not args.data_dir:
        df, fires = fetch_live_datasets(args.scope)
    else:
        df, fires = load_offline_datasets(args.data_dir)

    train_and_export(df, fires, args.scope)


if __name__ == "__main__":
    main()
