"""
Phase 10 — Scientific Evaluation & Visualization Generator

Generates 7 publication-ready PNG charts into public/outputs/plots/ (and outputs/plots/):
  1. actual_vs_predicted_pm25.png
  2. model_rmse_mae_comparison.png
  3. feature_importance.png
  4. timeseries_validation.png
  5. spatial_prediction_error.png
  6. hcho_fire_correlation.png
  7. aod_vs_predicted_pm25_maps.png
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.facecolor": "#0b1220",
    "axes.facecolor": "#111c2d",
    "axes.edgecolor": "#2d4566",
    "axes.labelcolor": "#dbe7f6",
    "text.color": "#e8f0fe",
    "xtick.color": "#9db7d5",
    "ytick.color": "#9db7d5",
    "grid.color": "#233652",
    "font.size": 9.5,
})


def generate_all_plots(
    eval_metrics: dict[str, Any],
    val_preds_df: pd.DataFrame,
    combined_df: pd.DataFrame,
    hcho_fire: dict[str, Any],
    out_dir: str | Path = "public/outputs/plots",
) -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prov = eval_metrics.get("data_provenance", "unknown")
    badge = f"Source: {prov}"
    saved: list[str] = []

    # 1. Actual vs. Predicted PM2.5 Scatter Plot
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    y_true = val_preds_df["pm25"].to_numpy()
    y_pred = val_preds_df["pred_best"].to_numpy()
    ax.scatter(y_true, y_pred, alpha=0.75, c="#00e5cc", edgecolors="#08101c", s=45)
    lim = max(float(np.max(y_true)), float(np.max(y_pred)), 10.0) * 1.05
    ax.plot([0, lim], [0, lim], "--", color="#ff6d00", lw=1.5, label="1:1 Ideal")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Actual CPCB PM₂.₅ (µg/m³)")
    ax.set_ylabel(f"Predicted PM₂.₅ ({eval_metrics.get('best_model', 'best')}) (µg/m³)")
    ax.set_title(f"Actual vs. Predicted Surface PM₂.₅\n{badge}")
    ax.grid(True, alpha=0.35)
    ax.legend()
    p1 = out / "actual_vs_predicted_pm25.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # 2. RMSE and MAE Model Comparison
    models_dict = eval_metrics.get("models", {})
    names = list(models_dict.keys())
    rmses = [models_dict[k]["time_split"]["rmse"] for k in names]
    maes = [models_dict[k]["time_split"]["mae"] for k in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.bar(x - 0.18, rmses, width=0.35, color="#3b9eff", label="RMSE (µg/m³)")
    ax.bar(x + 0.18, maes, width=0.35, color="#00e5cc", label="MAE (µg/m³)")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", " ").title() for n in names])
    ax.set_ylabel("Error (µg/m³)")
    ax.set_title(f"Model Comparison (Time-Split Validation)\n{badge}")
    ax.grid(True, axis="y", alpha=0.35)
    ax.legend()
    p2 = out / "model_rmse_mae_comparison.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # 3. Feature Importance Chart
    fi = eval_metrics.get("feature_importance", [])[:10]
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=150)
    if fi:
        f_names = [d["feature"] for d in fi][::-1]
        f_vals = [d["importance"] for d in fi][::-1]
        ax.barh(f_names, f_vals, color="#b46fff")
        ax.set_xlabel("Relative Importance (%)")
    ax.set_title(f"Top Feature Importances ({eval_metrics.get('best_model', '')})\n{badge}")
    ax.grid(True, axis="x", alpha=0.35)
    p3 = out / "feature_importance.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # 4. Time-Series Validation Graph
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=150)
    ts_df = val_preds_df.sort_values("timestamp")
    ax.plot(range(len(ts_df)), ts_df["pm25"], color="#00e5cc", lw=1.8, label="Actual PM₂.₅")
    ax.plot(range(len(ts_df)), ts_df["pred_best"], color="#ff9100", lw=1.6, ls="--", label="Predicted PM₂.₅")
    ax.set_xlabel("Chronological Validation Observation Index")
    ax.set_ylabel("PM₂.₅ (µg/m³)")
    ax.set_title(f"Time-Series Validation Holdout\n{badge}")
    ax.grid(True, alpha=0.35)
    ax.legend()
    p4 = out / "timeseries_validation.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # 5. Spatial Prediction Error Map
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    sc = ax.scatter(
        val_preds_df["lon"], val_preds_df["lat"],
        c=val_preds_df["error_best"], cmap="coolwarm", s=70, edgecolors="#ffffff", linewidths=0.5,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Prediction Error (Pred - Actual µg/m³)")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"Spatial Prediction Error Map\n{badge}")
    ax.grid(True, alpha=0.35)
    p5 = out / "spatial_prediction_error.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    # 6. HCHO & Fire Correlation Chart
    fig, ax1 = plt.subplots(figsize=(7.4, 4.2), dpi=150)
    series = hcho_fire.get("daily_series", [])
    if series:
        dates = [s["date"] for s in series]
        fires = [s["fires"] for s in series]
        hcho_vals = [s["mean_hcho"] for s in series]
        ax1.bar(dates, fires, color="#ff5200", alpha=0.65, label="NASA FIRMS Fires")
        ax1.set_ylabel("Daily Fire Detections", color="#ff9100")
        ax2 = ax1.twinx()
        ax2.plot(dates, hcho_vals, color="#b46fff", marker="o", lw=2, label=f"Mean HCHO ({hcho_fire.get('units', '')})")
        ax2.set_ylabel(f"Mean HCHO ({hcho_fire.get('units', '')})", color="#b46fff")
        ax1.tick_params(axis="x", rotation=30)
    ax1.set_title(f"Daily NASA FIRMS Fires vs. HCHO ({hcho_fire.get('hcho_source', 'N/A')})")
    ax1.grid(True, alpha=0.3)
    p6 = out / "hcho_fire_correlation.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p6))

    # 7. Satellite AOD vs. Predicted PM2.5 Comparison Maps
    aod_col = "insat_aod" if "insat_aod" in combined_df.columns and combined_df["insat_aod"].notna().any() else "aod"
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=150)
    if aod_col in combined_df.columns and combined_df[aod_col].notna().any():
        sL = axL.scatter(combined_df["lon"], combined_df["lat"], c=combined_df[aod_col], cmap="viridis", s=55)
        fig.colorbar(sL, ax=axL, label=f"{aod_col} (550nm)")
    axL.set_title(f"Satellite AOD ({aod_col})")
    axL.set_xlabel("Longitude (°E)")
    axL.set_ylabel("Latitude (°N)")
    axL.grid(True, alpha=0.3)

    sR = axR.scatter(val_preds_df["lon"], val_preds_df["lat"], c=val_preds_df["pred_best"], cmap="inferno", s=55)
    fig.colorbar(sR, ax=axR, label="Predicted PM₂.₅ (µg/m³)")
    axR.set_title("Predicted Surface PM₂.₅")
    axR.set_xlabel("Longitude (°E)")
    axR.grid(True, alpha=0.3)
    fig.suptitle(badge, y=1.02)
    p7 = out / "aod_vs_predicted_pm25_maps.png"
    fig.savefig(p7, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p7))

    return saved
