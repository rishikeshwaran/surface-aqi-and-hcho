"""
Extracts and consolidates NASA FIRMS archive ZIPs from datasets new/nasa firms/
into a single clean CSV under data/raw/fire/firms_india_combined.csv.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
import pandas as pd


def extract_firms_archives(
    zip_dir: str | Path = "datasets new/nasa firms",
    out_csv: str | Path = "data/raw/fire/firms_india_combined.csv",
) -> pd.DataFrame:
    zd = Path(zip_dir)
    if not zd.exists():
        return pd.DataFrame()

    frames = []
    for zp in sorted(zd.glob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if not name.lower().endswith(".csv"):
                    continue
                with zf.open(name) as fh:
                    df = pd.read_csv(fh)
                    df["archive_zip"] = zp.name
                    frames.append(df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined["acq_date"] = pd.to_datetime(combined["acq_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    combined = combined.dropna(subset=["latitude", "longitude", "acq_date"]).copy()
    combined = combined.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time", "satellite"])

    out_p = Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_p, index=False)
    return combined
