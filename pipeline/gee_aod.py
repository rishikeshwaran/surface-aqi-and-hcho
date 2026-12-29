r"""
Google Earth Engine Satellite AOD Extraction (Approved Substitute for Pending INSAT-3D)
Uses NASA MODIS MAIAC Terra+Aqua Daily 1 km AOD:
  Collection: MODIS/061/MCD19A2_GRANULES
  Band: Optical_Depth_055 (550nm AOD, scale factor 0.001)
Project ID: air-quality-project-519205
"""

from __future__ import annotations

from pathlib import Path
import ee
import pandas as pd

from pipeline.gee_s5p import init_gee


def extract_modis_aod_at_stations(
    stations_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    project_id: str = "air-quality-project-519205",
) -> pd.DataFrame:
    init_gee(project_id)
    pts = stations_df[["station", "lat", "lon"]].drop_duplicates(subset=["station"])
    fc = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([float(r["lon"]), float(r["lat"])]), {"station": str(r["station"])})
        for _, r in pts.iterrows()
    ])
    end_next = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"    GEE MODIS MAIAC AOD 550nm ({start_date}..{end_date})...", flush=True)
    ic = (
        ee.ImageCollection("MODIS/061/MCD19A2_GRANULES")
        .filterDate(start_date, end_next)
        .filterBounds(fc.geometry().bounds())
        .select(["Optical_Depth_055"])
    )

    def sample_img(img):
        date_str = img.date().format("YYYY-MM-dd")
        sampled = img.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=1000)
        return sampled.map(lambda f: f.set("date", date_str))

    fc_out = ic.map(sample_img).flatten().filter(ee.Filter.notNull(["first"]))
    feats = fc_out.getInfo().get("features", [])

    agg: dict[tuple[str, str], list[float]] = {}
    for feat in feats:
        props = feat.get("properties", {})
        st = props.get("station")
        d = props.get("date")
        val = props.get("first")
        if st and d and val is not None:
            aod = float(val) * 0.001
            if 0.0 <= aod <= 5.0:
                agg.setdefault((st, d), []).append(aod)

    rows = [
        {
            "station": st,
            "date": d,
            "modis_aod": round(sum(vals) / len(vals), 4),
            "aod_source": "MODIS_MAIAC_MCD19A2_GEE (Substitute for Pending INSAT-3D)",
        }
        for (st, d), vals in agg.items()
    ]
    return pd.DataFrame(rows)


def extract_india_land_modis_aod(
    start_date: str,
    end_date: str,
    scale_m: int = 85000,
    project_id: str = "air-quality-project-519205",
) -> pd.DataFrame:
    init_gee(project_id)
    india = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").filter(ee.Filter.eq("country_na", "India")).geometry()
    end_next = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    mean_im = (
        ee.ImageCollection("MODIS/061/MCD19A2_GRANULES")
        .filterDate(start_date, end_next)
        .filterBounds(india)
        .select(["Optical_Depth_055"])
        .mean()
        .multiply(0.001)
        .rename("modis_aod")
        .clip(india)
    )
    stacked = mean_im.addBands(ee.Image.pixelLonLat())
    pts = stacked.sample(region=india, scale=scale_m, geometries=False).getInfo()
    rows = []
    for feat in pts.get("features", []):
        p = feat.get("properties", {})
        if p.get("latitude") is None or p.get("longitude") is None or p.get("modis_aod") is None:
            continue
        rows.append({
            "lat": round(float(p["latitude"]), 3),
            "lon": round(float(p["longitude"]), 3),
            "modis_aod": round(float(p["modis_aod"]), 4),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    Path("data/raw/aod").mkdir(parents=True, exist_ok=True)
    cpcb = pd.read_csv("data/raw/cpcb/cpcb_delhi_daily.csv")
    oaq = pd.read_csv("data/raw/cpcb/openaq_india_daily.csv")
    stations = pd.concat([cpcb[["station", "lat", "lon"]], oaq[["station", "lat", "lon"]]]).drop_duplicates("station")
    p1 = extract_modis_aod_at_stations(stations, "2025-10-01", "2025-11-30")
    p2 = extract_modis_aod_at_stations(stations, "2026-03-01", "2026-05-31")
    out = pd.concat([p1, p2], ignore_index=True)
    out.to_csv("data/raw/aod/modis_stations_daily.csv", index=False)
    print("Saved MODIS MAIAC AOD rows:", len(out), "to data/raw/aod/modis_stations_daily.csv")
