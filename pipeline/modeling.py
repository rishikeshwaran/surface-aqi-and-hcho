"""
Phase 6 & 7 — Leakage-Free ML Training & Station/Time Validation

Trains and compares:
  1. Ridge Regression (baseline)
  2. Random Forest Regressor
  3. XGBoost Regressor

Uses ONLY satellite + meteorological + seasonal features (never CPCB ground pollutants)
to predict surface PM2.5 (ug/m^3).

Evaluates with:
  - Station-based GroupKFold (unseen stations)
  - Time-based chronological 80/20 split (future timestamps)

Saves:
  - models/pm25_best_model.pkl
  - models/feature_schema.json
  - models/evaluation_metrics.json
  - data/processed/validation_predictions.csv
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CANDIDATE_FEATURES = [
    "insat_aod",
    "aod",
    "aod_pblh_ratio",
    "hcho_mol_m2",
    "hcho",
    "pblh_m",
    "temp_c",
    "rh_pct",
    "wind_speed_ms",
    "wind_dir_deg",
    "pressure_hpa",
    "cloud_cover_pct",
    "precip_mm",
    "fires_100km_0_2d",
    "fire_frp_mw_100km",
    "doy_sin",
    "doy_cos",
]


def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    bias = float(np.mean(y_pred - y_true))
    return {
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "r2": round(r2, 3),
        "bias": round(bias, 3),
        "n": int(len(y_true)),
    }


def _build_models() -> dict[str, Any]:
    models: dict[str, Any] = {
        "ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=1.0)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)),
        ]),
    }
    try:
        import xgboost as xgb
        models["xgboost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", xgb.XGBRegressor(
                n_estimators=250, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=42,
            )),
        ])
    except ImportError:
        pass
    return models


def train_and_evaluate(
    df: pd.DataFrame,
    target_col: str = "pm25",
    model_dir: str | Path = "models",
    processed_dir: str | Path = "data/processed",
    data_provenance: str = "offline_satellite_cpcb",
) -> dict[str, Any]:
    if df.empty or target_col not in df.columns:
        raise ValueError(f"Training DataFrame empty or missing target '{target_col}'.")

    work = df.dropna(subset=[target_col]).copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce", utc=True)
    work = work.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    # Select only non-empty, leakage-free satellite/met features
    features = [c for c in CANDIDATE_FEATURES if c in work.columns and work[c].notna().sum() > 0]
    if not features:
        raise ValueError("No valid non-null satellite or meteorological features found in dataset.")

    if len(work) < 10:
        raise ValueError(f"Insufficient rows ({len(work)}) for meaningful train/validation split (need >= 10).")

    X = work[features]
    y = work[target_col].to_numpy(dtype=np.float64)

    # 1. Time-based chronological split (first 80% train, last 20% test)
    split_idx = max(1, min(len(work) - 2, int(len(work) * 0.8)))
    X_tr_t, X_te_t = X.iloc[:split_idx], X.iloc[split_idx:]
    y_tr_t, y_te_t = y[:split_idx], y[split_idx:]

    # 2. Station-based GroupKFold (if >= 3 unique stations)
    has_station_groups = "station" in work.columns and work["station"].nunique() >= 3
    n_splits = min(5, int(work["station"].nunique())) if has_station_groups else 0

    models = _build_models()
    results: dict[str, Any] = {}
    val_preds_df = work.iloc[split_idx:][["station", "lat", "lon", "timestamp", target_col]].copy() if "station" in work.columns else work.iloc[split_idx:][["lat", "lon", "timestamp", target_col]].copy()

    best_name = None
    best_rmse = float("inf")

    for name, pipe in models.items():
        # Time-based validation
        pipe.fit(X_tr_t, y_tr_t)
        pred_t = pipe.predict(X_te_t)
        time_metrics = _calc_metrics(y_te_t, pred_t)
        val_preds_df[f"pred_{name}"] = np.round(pred_t, 2)

        # Station-based GroupKFold validation
        station_metrics = None
        if has_station_groups:
            gkf = GroupKFold(n_splits=n_splits)
            groups = work["station"].astype(str).to_numpy()
            oof_true, oof_pred = [], []
            for tr_i, te_i in gkf.split(X, y, groups=groups):
                m_fold = _build_models()[name]
                m_fold.fit(X.iloc[tr_i], y[tr_i])
                p_fold = m_fold.predict(X.iloc[te_i])
                oof_true.append(y[te_i])
                oof_pred.append(p_fold)
            station_metrics = _calc_metrics(np.concatenate(oof_true), np.concatenate(oof_pred))

        score_rmse = station_metrics["rmse"] if station_metrics else time_metrics["rmse"]
        if score_rmse < best_rmse:
            best_rmse = score_rmse
            best_name = name

        results[name] = {
            "time_split": time_metrics,
            "station_group_cv": station_metrics,
        }

    # Fit best model on full dataset for deployment/inference
    best_pipe = _build_models()[best_name]
    best_pipe.fit(X, y)

    # Extract feature importance if available
    reg = best_pipe.named_steps["reg"]
    if hasattr(reg, "feature_importances_"):
        imps = reg.feature_importances_
    elif hasattr(reg, "coef_"):
        imps = np.abs(reg.coef_)
    else:
        imps = np.zeros(len(features))
    imp_sum = float(np.sum(imps)) or 1.0
    feature_importance = sorted(
        [{"feature": f, "importance": round(float(v / imp_sum * 100.0), 2)} for f, v in zip(features, imps)],
        key=lambda d: d["importance"],
        reverse=True,
    )

    val_preds_df["best_model"] = best_name
    val_preds_df["pred_best"] = val_preds_df[f"pred_{best_name}"]
    val_preds_df["error_best"] = np.round(val_preds_df["pred_best"] - val_preds_df[target_col], 2)

    m_dir = Path(model_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    p_dir = Path(processed_dir)
    p_dir.mkdir(parents=True, exist_ok=True)

    with open(m_dir / "pm25_best_model.pkl", "wb") as f:
        pickle.dump(best_pipe, f)

    schema = {
        "target": target_col,
        "target_unit": "ug/m^3",
        "features": features,
        "best_model": best_name,
        "data_provenance": data_provenance,
        "leakage_guard": "Excludes all ground-measured CPCB pollutants from X.",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (m_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    eval_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_provenance": data_provenance,
        "sample_count": int(len(work)),
        "station_count": int(work["station"].nunique()) if "station" in work.columns else 0,
        "best_model": best_name,
        "features": features,
        "models": results,
        "feature_importance": feature_importance,
    }
    (m_dir / "evaluation_metrics.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    val_preds_df.to_csv(p_dir / "validation_predictions.csv", index=False)

    return eval_payload
