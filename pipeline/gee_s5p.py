r"""
Google Earth Engine Sentinel-5P TROPOMI Extraction (NO2, SO2, CO, O3, HCHO)
Project ID: air-quality-project-519205

Requires one-time interactive authorization:
  .\.venv\Scripts\earthengine.exe authenticate
"""

from __future__ import annotations

from pathlib import Path
import ee
import pandas as pd

S5P_BANDS = {
    "no2":  ("COPERNICUS/S5P/OFFL/L3_NO2",  "tropospheric_NO2_column_number_density"),
    "so2":  ("COPERNICUS/S5P/OFFL/L3_SO2",  "SO2_column_number_density"),
    "co":   ("COPERNICUS/S5P/OFFL/L3_CO",   "CO_column_number_density"),
    "o3":   ("COPERNICUS/S5P/OFFL/L3_O3",   "O3_column_number_density"),
    "hcho": ("COPERNICUS/S5P/OFFL/L3_HCHO", "tropospheric_HCHO_column_number_density"),
}


def init_gee(project_id: str = "air-quality-project-519205"):
    ee.Initialize(project=project_id)


def extract_s5p_at_stations(
    stations_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    project_id: str = "air-quality-project-519205",
) -> pd.DataFrame:
    """Extract daily Sentinel-5P TROPOMI L3 values at unique station coordinates using server-side GEE mapping."""
    init_gee(project_id)
    pts = stations_df[["station", "lat", "lon"]].drop_duplicates(subset=["station"])
    fc = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([float(r["lon"]), float(r["lat"])]), {"station": str(r["station"])})
        for _, r in pts.iterrows()
    ])

    end_next = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    all_rows: dict[tuple[str, str], dict] = {}

    for var_key, (col_id, band_name) in S5P_BANDS.items():
        print(f"    GEE S5P {var_key.upper()} ({start_date}..{end_date})...", flush=True)
        ic = ee.ImageCollection(col_id).filterDate(start_date, end_next).filterBounds(fc.geometry().bounds())
        if var_key != "co":
            ic = ic.map(lambda img: img.updateMask(img.select("cloud_fraction").lt(0.3)))

        def sample_img(img):
            date_str = img.date().format("YYYY-MM-dd")
            sampled = img.select([band_name]).reduceRegions(
                collection=fc,
                reducer=ee.Reducer.first(),
                scale=5500,
            )
            return sampled.map(lambda f: f.set("date", date_str))

        fc_out = ic.map(sample_img).flatten().filter(ee.Filter.notNull(["first"]))
        feats = fc_out.getInfo().get("features", [])
        for feat in feats:
            props = feat.get("properties", {})
            st = props.get("station")
            d = props.get("date")
            val = props.get("first")
            if st and d and val is not None:
                k = (st, d)
                if k not in all_rows:
                    all_rows[k] = {"station": st, "date": d, "source": "Sentinel-5P_GEE"}
                # Average if multiple overpasses fall on the same UTC date
                col = f"s5p_{var_key}"
                if col in all_rows[k]:
                    all_rows[k][col] = 0.5 * (all_rows[k][col] + float(val))
                else:
                    all_rows[k][col] = float(val)

    return pd.DataFrame(list(all_rows.values()))


if __name__ == "__main__":
    Path("data/raw/sentinel5p").mkdir(parents=True, exist_ok=True)
    cpcb = pd.read_csv("data/raw/cpcb/cpcb_delhi_daily.csv")
    oaq = pd.read_csv("data/raw/cpcb/openaq_india_daily.csv")
    stations = pd.concat([cpcb[["station", "lat", "lon"]], oaq[["station", "lat", "lon"]]]).drop_duplicates("station")
    print("Extracting S5P for stations:", stations["station"].tolist(), flush=True)
    p1 = extract_s5p_at_stations(stations, "2025-10-01", "2025-11-30")
    p2 = extract_s5p_at_stations(stations, "2026-03-01", "2026-05-31")
    out = pd.concat([p1, p2], ignore_index=True)
    out.to_csv("data/raw/sentinel5p/s5p_stations_daily.csv", index=False)
    print("Saved rows:", len(out), "to data/raw/sentinel5p/s5p_stations_daily.csv")
