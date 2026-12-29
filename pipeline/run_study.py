"""
SkyAQI Study-Period Pipeline Runner (2025-10-01..2025-11-30 & 2026-03-01..2026-05-31)

Combines real ingested datasets:
  - CPCB Delhi Excel (CPCB_CCR_Excel) + OpenAQ v3 (OpenAQ_v3)
  - Copernicus CDS ERA5 Single Levels (ERA5_CDS)
  - NASA FIRMS Archive (1.44M detections)
  - Optional Sentinel-5P GEE (if earthengine authenticate has been run)
  - Optional INSAT-3D MOSDAC hook (when approved)

Trains Random Forest, Ridge, and XGBoost on unseen locations (GroupKFold)
and unseen dates (chronological split) for PM2.5, PM10, NO2, SO2, CO, and O3.
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.cpcb import evaluate_cpcb_aqi
from pipeline.visualize import generate_all_plots

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "outputs" / "reports"
PUBLIC_DATA = ROOT / "public" / "data"
PUBLIC_PLOTS = ROOT / "public" / "outputs" / "plots"

TARGETS = ["pm25", "pm10", "no2", "so2", "co", "o3"]
BASE_FEATURES = [
    "temp_c", "rh_pct", "wind_speed_ms", "wind_dir_deg", "pressure_hpa",
    "pblh_m", "cloud_cover_pct", "precip_mm",
    "fires_100km_0_2d", "fire_frp_mw_100km", "doy_sin", "doy_cos",
]
OPT_SAT_FEATURES = ["insat_aod", "s5p_no2", "s5p_so2", "s5p_co", "s5p_o3", "s5p_hcho"]


def _haversine_km(lat1, lon1, lat2_arr, lon2_arr):
    r = 6371.0
    la1, lo1 = np.radians(lat1), np.radians(lon1)
    la2, lo2 = np.radians(lat2_arr), np.radians(lon2_arr)
    a = np.sin((la2 - la1) / 2.0) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _metrics(y_true, y_pred):
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 3) if len(y_true) > 1 else 0.0,
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "bias": round(float(np.mean(y_pred - y_true)), 3),
        "n": int(len(y_true)),
    }


def _make_reg(kind: str):
    if kind == "ridge":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=1.0))])
    if kind == "random_forest":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("reg", RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1))])
    import xgboost as xgb
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("reg", xgb.XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42))])


def build_real_daily_table() -> pd.DataFrame:
    frames = []
    cpcb_p = RAW / "cpcb" / "cpcb_delhi_daily.csv"
    oq_p = RAW / "cpcb" / "openaq_india_daily.csv"
    if cpcb_p.exists():
        frames.append(pd.read_csv(cpcb_p))
    if oq_p.exists():
        frames.append(pd.read_csv(oq_p))
    if not frames:
        raise FileNotFoundError("No CPCB or OpenAQ daily CSVs found in data/raw/cpcb/.")

    ground = pd.concat(frames, ignore_index=True)
    ground["date"] = pd.to_datetime(ground["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    ground = ground.dropna(subset=["station", "date", "lat", "lon"]).copy()
    in_crop = (ground["date"] >= "2025-10-01") & (ground["date"] <= "2025-11-30")
    in_fire = (ground["date"] >= "2026-03-01") & (ground["date"] <= "2026-05-31")
    ground = ground[in_crop | in_fire].copy()
    ground["study_period"] = np.where(
        ground["date"] <= "2025-11-30", "crop_burning_2025", "forest_fires_2026"
    )

    # Match ERA5 daily (snap lat/lon to nearest 0.5 deg grid point)
    era5_p = RAW / "weather" / "era5_india_daily.csv"
    if era5_p.exists():
        era5 = pd.read_csv(era5_p)
        ground["lat_05"] = (ground["lat"] * 2.0).round() / 2.0
        ground["lon_05"] = (ground["lon"] * 2.0).round() / 2.0
        era5["lat_05"] = (era5["lat"] * 2.0).round() / 2.0
        era5["lon_05"] = (era5["lon"] * 2.0).round() / 2.0
        wx_cols = ["date", "lat_05", "lon_05", "temp_c", "rh_pct", "wind_speed_ms", "wind_dir_deg", "pressure_hpa", "pblh_m", "cloud_cover_pct", "precip_mm"]
        era5_sub = era5[wx_cols].drop_duplicates(subset=["date", "lat_05", "lon_05"])
        ground = pd.merge(ground, era5_sub, on=["date", "lat_05", "lon_05"], how="left")
        ground = ground.drop(columns=["lat_05", "lon_05"])

    # Match NASA FIRMS (100 km radius, 0-2 days prior)
    firms_p = RAW / "fire" / "firms_india_combined.csv"
    ground["fires_100km_0_2d"] = 0
    ground["fire_frp_mw_100km"] = 0.0
    if firms_p.exists():
        firms = pd.read_csv(firms_p, usecols=["latitude", "longitude", "acq_date", "frp"])
        firms["acq_ts"] = pd.to_datetime(firms["acq_date"], errors="coerce")
        firms = firms.dropna(subset=["acq_ts"])
        # Index fires by date for fast lookup
        by_date = {d: g for d, g in firms.groupby("acq_date")}
        unique_pairs = ground[["lat", "lon", "date"]].drop_duplicates()
        cache_f = {}
        for _, r in unique_pairs.iterrows():
            d0 = pd.Timestamp(r["date"])
            c_cnt, c_frp = 0, 0.0
            for lag in (0, 1, 2):
                ds = (d0 - pd.Timedelta(days=lag)).strftime("%Y-%m-%d")
                fg = by_date.get(ds)
                if fg is None:
                    continue
                sub = fg[(fg["latitude"].sub(r["lat"]).abs() <= 1.0) & (fg["longitude"].sub(r["lon"]).abs() <= 1.1)]
                if sub.empty:
                    continue
                dists = _haversine_km(r["lat"], r["lon"], sub["latitude"].to_numpy(), sub["longitude"].to_numpy())
                m = dists <= 100.0
                if np.any(m):
                    c_cnt += int(np.sum(m))
                    c_frp += float(np.sum(sub["frp"].to_numpy()[m]))
            cache_f[(r["lat"], r["lon"], r["date"])] = (c_cnt, round(c_frp, 2))

        ground["fires_100km_0_2d"] = [cache_f[(la, lo, da)][0] for la, lo, da in zip(ground["lat"], ground["lon"], ground["date"])]
        ground["fire_frp_mw_100km"] = [cache_f[(la, lo, da)][1] for la, lo, da in zip(ground["lat"], ground["lon"], ground["date"])]

    # Merge Sentinel-5P GEE if available
    s5p_p = RAW / "sentinel5p" / "s5p_stations_daily.csv"
    if s5p_p.exists():
        s5p = pd.read_csv(s5p_p)
        ground = pd.merge(ground, s5p.drop(columns=["source"], errors="ignore"), on=["station", "date"], how="left")

    # Merge INSAT-3D hook if available (never fabricated)
    ground["insat_aod"] = np.nan

    doy = pd.to_datetime(ground["date"]).dt.day_of_year
    ground["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.0)
    ground["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.0)

    PROC.mkdir(parents=True, exist_ok=True)
    ground.to_csv(PROC / "combined_daily_training_table.csv", index=False)
    return ground


def train_all_targets(df: pd.DataFrame) -> dict:
    MODELS.mkdir(parents=True, exist_ok=True)
    features = [c for c in BASE_FEATURES + OPT_SAT_FEATURES if c in df.columns and df[c].notna().sum() > 0]
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_provenance": (
            "Real CPCB_CCR_Excel + OpenAQ_v3 + Sentinel-5P_GEE + ERA5_CDS + NASA_FIRMS (INSAT AOD pending approval)"
            if (RAW / "sentinel5p" / "s5p_stations_daily.csv").exists()
            else "Real CPCB_CCR_Excel + OpenAQ_v3 + ERA5_CDS + NASA_FIRMS (INSAT AOD pending approval; S5P GEE pending)"
        ),
        "total_rows": int(len(df)),
        "sources": df["source"].value_counts().to_dict(),
        "features": features,
        "targets": {},
    }

    pm25_val_df = None
    for tgt in TARGETS:
        sub = df.dropna(subset=[tgt]).sort_values("date").reset_index(drop=True)
        if len(sub) < 20:
            summary["targets"][tgt] = {"available": False, "n": int(len(sub))}
            continue

        X = sub[features]
        y = sub[tgt].to_numpy(dtype=np.float64)
        split = max(5, min(len(sub) - 4, int(len(sub) * 0.8)))
        X_tr, X_te, y_tr, y_te = X.iloc[:split], X.iloc[split:], y[:split], y[split:]

        n_st = int(sub["station"].nunique())
        tgt_res = {"available": True, "n": int(len(sub)), "stations": n_st, "models": {}}

        best_name, best_rmse = None, float("inf")
        val_frame = sub.iloc[split:][["station", "date", "lat", "lon", "source", tgt]].copy()

        for mname in ("random_forest", "ridge", "xgboost"):
            m = _make_reg(mname)
            m.fit(X_tr, y_tr)
            p_time = m.predict(X_te)
            t_met = _metrics(y_te, p_time)
            val_frame[f"pred_{mname}"] = np.round(p_time, 2)

            st_met = None
            if n_st >= 3:
                gkf = GroupKFold(n_splits=min(5, n_st))
                oof_t, oof_p = [], []
                for tr_i, te_i in gkf.split(X, y, groups=sub["station"].astype(str).to_numpy()):
                    mf = _make_reg(mname)
                    mf.fit(X.iloc[tr_i], y[tr_i])
                    oof_t.append(y[te_i])
                    oof_p.append(mf.predict(X.iloc[te_i]))
                st_met = _metrics(np.concatenate(oof_t), np.concatenate(oof_p))

            tgt_res["models"][mname] = {"time_split": t_met, "station_group_cv": st_met}
            score = st_met["rmse"] if st_met else t_met["rmse"]
            if score < best_rmse:
                best_rmse = score
                best_name = mname

        tgt_res["best_model"] = best_name
        summary["targets"][tgt] = tgt_res

        # Save best model per target
        best_m = _make_reg(best_name)
        best_m.fit(X, y)
        with open(MODELS / f"{tgt}_best_model.pkl", "wb") as f:
            pickle.dump(best_m, f)

        if tgt == "pm25":
            val_frame["best_model"] = best_name
            val_frame["pred_best"] = val_frame[f"pred_{best_name}"]
            val_frame["error_best"] = np.round(val_frame["pred_best"] - val_frame["pm25"], 2)
            val_frame["timestamp"] = val_frame["date"]
            val_frame.to_csv(PROC / "validation_predictions.csv", index=False)
            pm25_val_df = val_frame

            reg = best_m.named_steps["reg"]
            imps = reg.feature_importances_ if hasattr(reg, "feature_importances_") else np.abs(reg.coef_)
            s_imp = float(np.sum(imps)) or 1.0
            summary["pm25_feature_importance"] = sorted(
                [{"feature": f, "importance": round(float(v / s_imp * 100.0), 2)} for f, v in zip(features, imps)],
                key=lambda d: d["importance"],
                reverse=True,
            )

    REPORTS.mkdir(parents=True, exist_ok=True)
    (MODELS / "multi_target_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Also build dashboard-compatible summary + plots for PM2.5
    if pm25_val_df is not None and "pm25" in summary["targets"]:
        pm_eval = {
            "generated_at_utc": summary["generated_at_utc"],
            "data_provenance": summary["data_provenance"],
            "sample_count": summary["targets"]["pm25"]["n"],
            "station_count": summary["targets"]["pm25"]["stations"],
            "best_model": summary["targets"]["pm25"]["best_model"],
            "features": features,
            "models": summary["targets"]["pm25"]["models"],
            "feature_importance": summary.get("pm25_feature_importance", []),
        }
        PUBLIC_DATA.mkdir(parents=True, exist_ok=True)
        (PUBLIC_DATA / "model_metrics.json").write_text(json.dumps(pm_eval, indent=2), encoding="utf-8")
        (PUBLIC_DATA / "multi_target_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        generate_all_plots(pm_eval, pm25_val_df, df, {"available": False, "daily_series": []}, out_dir=PUBLIC_PLOTS)

    return summary


if __name__ == "__main__":
    tbl = build_real_daily_table()
    print(f"Combined real daily table: {len(tbl)} rows, {tbl['station'].nunique()} stations, sources: {tbl['source'].value_counts().to_dict()}")
    res = train_all_targets(tbl)
    for tgt, info in res["targets"].items():
        if info.get("available"):
            bm = info["best_model"]
            print(f"  {tgt.upper():5s} | n={info['n']:4d} | stations={info['stations']:2d} | best={bm:13s} | time={info['models'][bm]['time_split']} | station_cv={info['models'][bm]['station_group_cv']}")
        else:
            print(f"  {tgt.upper():5s} | insufficient rows ({info.get('n', 0)})")
