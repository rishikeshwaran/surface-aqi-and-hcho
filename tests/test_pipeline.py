"""
Comprehensive unit & integration tests for the SkyAQI scientific Python pipeline.
Tests real HDF5 (h5py), NetCDF4 (netCDF4), CPCB AQI rules, spatial-temporal matching,
leakage-free ML training (Ridge, RandomForest, XGBoost), HCHO-fire analysis,
and error handling for missing/corrupt files.
"""

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import netCDF4
import numpy as np
import pandas as pd

from pipeline.cpcb import evaluate_cpcb_aqi, read_cpcb_csv
from pipeline.cpcb_ingest import assign_india_region, ingest_all_cpcb
from pipeline.hcho_fire import analyze_hcho_and_fires
from pipeline.insat3d import read_insat3d_file
from pipeline.modeling import train_and_evaluate
from pipeline.preprocess import build_combined_dataset
from pipeline.sentinel5p import detect_s5p_hcho_hotspots, read_sentinel5p_file
from pipeline.visualize import generate_all_plots


class TestSkyAQIPipeline(unittest.TestCase):
    def test_cpcb_single_vs_complete_aqi(self):
        # Single pollutant PM2.5 -> must NOT be labeled complete CPCB AQI
        res_single = evaluate_cpcb_aqi({"pm25": 75.0})
        self.assertFalse(res_single["is_complete_cpcb_aqi"])
        self.assertIsNone(res_single["cpcb_overall_aqi"])
        self.assertIsNotNone(res_single["pm25_sub_index"])

        # >= 3 pollutants with PM2.5 -> valid complete CPCB AQI
        res_full = evaluate_cpcb_aqi({"pm25": 75.0, "pm10": 120.0, "no2": 45.0})
        self.assertTrue(res_full["is_complete_cpcb_aqi"])
        self.assertEqual(res_full["valid_pollutant_count"], 3)
        self.assertIsNotNone(res_full["cpcb_overall_aqi"])

    def test_insat3d_hdf5_ingestion_and_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / "3DIMG_15NOV2023_0630_L2B_AOD.h5"
            with h5py.File(h5_path, "w") as f:
                aod = np.array([[0.45, -999.0], [0.85, 0.25]], dtype=np.float32)
                lat = np.array([[31.1, 31.2], [28.6, 55.0]], dtype=np.float32)  # 55.0 outside India
                lon = np.array([[75.3, 75.4], [77.2, 77.3]], dtype=np.float32)
                qa = np.array([[0, 0], [1, 3]], dtype=np.int16)  # qa=3 should be filtered if in bounds
                ds_aod = f.create_dataset("AOD", data=aod)
                ds_aod.attrs["_FillValue"] = -999.0
                f.create_dataset("Latitude", data=lat)
                f.create_dataset("Longitude", data=lon)
                f.create_dataset("Quality_Flag", data=qa)

            df, meta = read_insat3d_file(h5_path)
            self.assertEqual(meta["raw_pixels"], 4)
            self.assertEqual(len(df), 2)
            self.assertEqual(df["source"].iloc[0], "INSAT-3D (MOSDAC)")
            self.assertTrue((df["insat_aod"] >= 0).all())

    def test_sentinel5p_netcdf4_and_qa_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            nc_path = Path(tmp) / "S5P_OFFL_L2__HCHO___20231115T073000.nc"
            with netCDF4.Dataset(nc_path, "w") as ds:
                prod = ds.createGroup("PRODUCT")
                prod.createDimension("y", 2)
                prod.createDimension("x", 2)
                v_lat = prod.createVariable("latitude", "f4", ("y", "x"))
                v_lon = prod.createVariable("longitude", "f4", ("y", "x"))
                v_hcho = prod.createVariable("formaldehyde_tropospheric_vertical_column", "f4", ("y", "x"))
                v_hcho.units = "mol m-2"
                v_qa = prod.createVariable("qa_value", "f4", ("y", "x"))

                v_lat[:] = [[31.1, 31.2], [28.6, 13.1]]
                v_lon[:] = [[75.3, 75.4], [77.2, 80.2]]
                v_hcho[:] = [[0.00015, 0.00045], [0.00012, 0.00080]]
                v_qa[:] = [[0.9, 0.85], [0.2, 0.95]]  # 0.2 should be filtered out (<0.5)

            df, meta = read_sentinel5p_file(nc_path, qa_min=0.5)
            self.assertEqual(len(df), 3)
            self.assertEqual(meta["units"], "mol m-2")
            hs = detect_s5p_hcho_hotspots(df, z_threshold=1.0)
            self.assertIn("is_hotspot", hs.columns)
            self.assertEqual(int(hs["is_hotspot"].sum()), 1)

    def test_invalid_files_raise_clean_errors(self):
        with self.assertRaises(FileNotFoundError):
            read_insat3d_file("non_existent_insat.h5")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.txt"
            bad.write_text("hello")
            with self.assertRaises(ValueError):
                read_insat3d_file(bad)
            with self.assertRaises(ValueError):
                read_sentinel5p_file(bad)

    def test_end_to_end_matching_ml_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create 18 observations across 3 stations & 6 days
            dates = pd.date_range("2026-11-01", periods=6, freq="D", tz="UTC")
            stations = [("Amritsar", 31.63, 74.87), ("Delhi", 28.61, 77.21), ("Chennai", 13.08, 80.27)]
            cpcb_rows, insat_rows, s5p_rows, wx_rows, fire_rows = [], [], [], [], []
            rng = np.random.default_rng(42)
            for d_idx, dt in enumerate(dates):
                for st_name, la, lo in stations:
                    aod = 0.25 + 0.1 * d_idx + (0.2 if st_name == "Delhi" else 0.0)
                    pblh = 500.0 + 100.0 * (2 - (d_idx % 3))
                    pm25 = 20.0 + 95.0 * aod + (12000.0 / pblh) + float(rng.normal(0, 3))
                    ts = dt.isoformat()
                    cpcb_rows.append({"station": st_name, "lat": la, "lon": lo, "timestamp": ts, "pm25": round(pm25, 1), "pm10": round(pm25 * 1.4, 1), "no2": 32.0})
                    insat_rows.append({"lat": la, "lon": lo, "timestamp": ts, "aod": round(aod, 3), "qa_flag": 0})
                    s5p_rows.append({"lat": la, "lon": lo, "timestamp": ts, "hcho": round(0.0001 + 0.00005 * d_idx, 6), "qa_value": 0.9})
                    wx_rows.append({"lat": la, "lon": lo, "timestamp": ts, "temp_c": 22.0 + d_idx, "rh_pct": 55.0, "wind_speed_ms": 2.5, "wind_dir_deg": 300.0, "pressure_hpa": 1005.0, "pblh_m": pblh, "cloud_cover_pct": 15.0, "precip_mm": 0.0})
                fire_rows.append({"lat": 31.5, "lon": 75.0, "date": dt.strftime("%Y-%m-%d"), "frp": 25.0 + d_idx * 5.0})

            cpcb_p = root / "cpcb.csv"
            insat_p = root / "insat.csv"
            s5p_p = root / "s5p.csv"
            pd.DataFrame(cpcb_rows).to_csv(cpcb_p, index=False)
            pd.DataFrame(insat_rows).to_csv(insat_p, index=False)
            pd.DataFrame(s5p_rows).to_csv(s5p_p, index=False)

            cpcb_df, _ = read_cpcb_csv(cpcb_p)
            insat_df, _ = read_insat3d_file(insat_p)
            s5p_df, _ = read_sentinel5p_file(s5p_p)
            wx_df = pd.DataFrame(wx_rows)
            f_df = pd.DataFrame(fire_rows)

            combined, rep = build_combined_dataset(
                cpcb_df, insat_df, s5p_df, wx_df, f_df,
                out_csv=root / "combined.csv",
                report_dir=root / "reports",
            )
            self.assertEqual(rep["total_rows"], 18)
            self.assertEqual(rep["source_coverage"]["insat3d_matched_rows"], 18)
            self.assertEqual(rep["source_coverage"]["sentinel5p_matched_rows"], 18)

            metrics = train_and_evaluate(
                combined,
                model_dir=root / "models",
                processed_dir=root / "processed",
                data_provenance="unit_test_pipeline",
            )
            self.assertIn("ridge", metrics["models"])
            self.assertIn("random_forest", metrics["models"])
            self.assertIn("xgboost", metrics["models"])
            self.assertTrue((root / "models" / "pm25_best_model.pkl").exists())

            hf = analyze_hcho_and_fires(s5p_df, f_df, wx_df, out_path=root / "reports" / "hf.json")
            self.assertTrue(hf["available"])
            self.assertIn("mol", hf["units"])

            val_preds = pd.read_csv(root / "processed" / "validation_predictions.csv")
            plots = generate_all_plots(metrics, val_preds, combined, hf, out_dir=root / "plots")
            self.assertEqual(len(plots), 7)
            for p in plots:
                self.assertTrue(Path(p).exists())

    def test_task1_cpcb_region_and_dedup(self):
        self.assertEqual(assign_india_region(28.65, 77.31), "North / IGP")
        self.assertEqual(assign_india_region(13.08, 80.27), "South")
        self.assertEqual(assign_india_region(19.08, 72.88), "West")
        self.assertEqual(assign_india_region(22.57, 88.36), "East")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpcb_dir = root / "cpcb"
            cpcb_dir.mkdir()
            pd.DataFrame([
                {"station": "StA", "date": "2025-10-15", "lat": 28.6, "lon": 77.2, "pm25": 90.0, "pm10": 150.0, "no2": 40.0, "source": "OpenAQ_v3"},
                {"station": "StA", "date": "2025-10-15", "lat": 28.6, "lon": 77.2, "pm25": 95.0, "pm10": 155.0, "no2": 42.0, "source": "CPCB_CCR_Excel"},
                {"station": "StB", "date": "2026-04-10", "lat": 13.08, "lon": 80.27, "pm25": 45.0, "pm10": 70.0, "no2": 22.0, "source": "CPCB_CSV"},
                {"station": "StOut", "date": "2024-01-01", "lat": 19.0, "lon": 72.8, "pm25": 50.0, "source": "CPCB_CSV"},
            ]).to_csv(cpcb_dir / "sample.csv", index=False)
            df, rep = ingest_all_cpcb(
                cpcb_dir=cpcb_dir,
                extra_dir=None,
                out_csv=root / "out.csv",
                report_json=root / "rep.json",
            )
            self.assertEqual(rep["total_rows"], 2)  # StOut filtered + StA deduplicated
            self.assertEqual(rep["total_stations"], 2)
            self.assertEqual(float(df[df["station"] == "StA"]["pm25"].iloc[0]), 95.0)
            self.assertIn("North / IGP", rep["by_region"])
            self.assertIn("South", rep["by_region"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
