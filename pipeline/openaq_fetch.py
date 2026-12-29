"""
Fetches real daily ground-station measurements across India from OpenAQ v3
across Delhi-NCR, Punjab, South India (Tamil Nadu/Karnataka), and Mumbai
for both study periods (2025-10-01..2025-11-30 and 2026-03-01..2026-05-31),
using OPENAQ_API_KEY from .env. Tags every row with source = "OpenAQ_v3".
"""

from __future__ import annotations

import os
from pathlib import Path
import time
import requests
import numpy as np
import pandas as pd

from pipeline.cpcb import evaluate_cpcb_aqi

OPENAQ_BASE = "https://api.openaq.org/v3"
TARGET_PARAMS = {"pm25", "pm10", "no2", "so2", "co", "o3"}

REGION_BBOXES = [
    ("Delhi-NCR", "76.8,28.3,77.6,28.9"),
    ("Punjab",    "74.0,29.8,76.8,32.2"),
    ("SouthIndia","76.5,8.5,80.4,13.4"),
    ("Mumbai",    "72.7,18.8,73.2,19.4"),
]


def _load_env_key() -> str:
    if os.environ.get("OPENAQ_API_KEY"):
        return os.environ["OPENAQ_API_KEY"].strip()
    env_p = Path(".env")
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENAQ_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("OPENAQ_API_KEY not found in environment or .env")


def fetch_openaq_india_daily(
    periods: list[tuple[str, str]] = [("2025-10-01", "2025-11-30"), ("2026-03-01", "2026-05-31")],
    per_region: int = 4,
    out_csv: str | Path = "data/raw/cpcb/openaq_india_daily.csv",
) -> pd.DataFrame:
    key = _load_env_key()
    headers = {"X-API-Key": key}

    candidates = []
    seen_ids = set()
    for r_name, bbox in REGION_BBOXES:
        r = requests.get(f"{OPENAQ_BASE}/locations", params={"bbox": bbox, "limit": 30}, headers=headers, timeout=20)
        r.raise_for_status()
        picked = 0
        for loc in r.json().get("results", []):
            if loc["id"] in seen_ids:
                continue
            dt_last = (loc.get("datetimeLast") or {}).get("utc", "")
            dt_first = (loc.get("datetimeFirst") or {}).get("utc", "")
            if not dt_last or dt_last < "2026-03-01":
                continue
            if dt_first and dt_first > "2025-11-30":
                continue
            coords = loc.get("coordinates") or {}
            if coords.get("latitude") is None or coords.get("longitude") is None:
                continue
            sensors = [
                (s["id"], (s.get("parameter") or {}).get("name"), (s.get("parameter") or {}).get("units"))
                for s in (loc.get("sensors") or [])
                if (s.get("parameter") or {}).get("name") in TARGET_PARAMS
            ]
            if len(sensors) >= 3:
                seen_ids.add(loc["id"])
                candidates.append({
                    "id": loc["id"],
                    "region": r_name,
                    "station": loc.get("name") or f"OpenAQ-{loc['id']}",
                    "lat": float(coords["latitude"]),
                    "lon": float(coords["longitude"]),
                    "sensors": sensors,
                })
                picked += 1
                if picked >= per_region:
                    break

    print(f"    OpenAQ: querying {len(candidates)} multi-region Indian CPCB/SPCB stations...", flush=True)
    daily_map: dict[tuple[str, str], dict] = {}

    for idx, st in enumerate(candidates):
        for s_id, param, unit in st["sensors"]:
            for start_d, end_d in periods:
                try:
                    resp = requests.get(
                        f"{OPENAQ_BASE}/sensors/{s_id}/days",
                        params={"datetime_from": f"{start_d}T00:00:00Z", "datetime_to": f"{end_d}T23:59:59Z", "limit": 200},
                        headers=headers,
                        timeout=20,
                    )
                    if resp.status_code == 429:
                        time.sleep(1.2)
                        resp = requests.get(
                            f"{OPENAQ_BASE}/sensors/{s_id}/days",
                            params={"datetime_from": f"{start_d}T00:00:00Z", "datetime_to": f"{end_d}T23:59:59Z", "limit": 200},
                            headers=headers,
                            timeout=20,
                        )
                    if not resp.ok:
                        continue
                    for item in resp.json().get("results", []):
                        val = item.get("value")
                        if val is None or not np.isfinite(val) or val < 0:
                            continue
                        if param == "co" and ((unit and "µg" in unit.lower()) or val > 60):
                            val = float(val) / 1000.0
                        date_str = ((item.get("period") or {}).get("datetimeFrom") or {}).get("local", "")[:10]
                        if not date_str:
                            date_str = ((item.get("period") or {}).get("datetimeFrom") or {}).get("utc", "")[:10]
                        if not (start_d <= date_str <= end_d):
                            continue
                        k = (st["station"], date_str)
                        if k not in daily_map:
                            daily_map[k] = {
                                "station": st["station"],
                                "date": date_str,
                                "lat": st["lat"],
                                "lon": st["lon"],
                                "source": "OpenAQ_v3",
                            }
                        daily_map[k][param] = round(float(val), 3)
                except Exception:
                    continue
        if (idx + 1) % 4 == 0:
            print(f"    OpenAQ progress: {idx + 1}/{len(candidates)} stations ({len(daily_map)} station-days)", flush=True)
            if daily_map:
                pd.DataFrame(list(daily_map.values())).to_csv(out_csv, index=False)

    df = pd.DataFrame(list(daily_map.values()))
    if not df.empty:
        aqi_info = df.apply(lambda r: evaluate_cpcb_aqi(r.to_dict()), axis=1, result_type="expand")
        df = pd.concat([df.reset_index(drop=True), aqi_info.reset_index(drop=True)], axis=1)
        out_p = Path(out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)
    return df
