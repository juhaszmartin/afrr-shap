"""Downloads Elia's (Belgian TSO) generation per fuel type, hourly means from 2020 on.

    PYTHONPATH=src python scripts/elia_download.py          # every month from January 2020, about 30 s
    PYTHONPATH=src python scripts/elia_download.py 2026     # re-download from this year on

ENTSO-E's BE generation equals this source in 2020 and since 31 December 2025, but not between (compared per hour on
2026-12-25, 2020 to October 2026):
- classification: Elia sorts the plants in a new way from 1 January 2021 (local). ENTSO-E kept the old one until 30 December
  2025, with 250-410 MW of gas, 165-175 MW of biomass and 25-65 MW of oil-fired plants under "Other" and part of the
  run-of-river plants missing;
- gas, biomass, oil and other together: 230-580 MW too low in April, May, July and August 2023, partly too low in June and
  September 2023 and June 2025, 230 MW too high in July 2025; within 60 MW of about 2,600 in all other months;
- onshore wind: 195 MW too high from 26 November to 30 December 2025 (Elia's wind power data, ods031, agree with this source);
- pumped storage: up to 300 MW too low in 2023, one unit seems to be missing.
So BE generation is read from here (preprocess_all.ELIA_SOURCES), and from ENTSO-E for 2019. The four thermal series are added
into one (preprocess_all.MERGE_COLUMNS), because 2019 and 2020 are in the old classification in both sources.

Source: https://opendata.elia.be/explore/dataset/ods201/ (public, no key), added up per hour by the service.

Writes data/raw/elia/year=YYYY/data.parquet (UTC years): timestamp (period start) and one column per fuel type (MW). A
quarter-hour that Elia leaves blank counts as zero, as on ENTSO-E: pumped storage while it only pumps, offshore wind in a calm
and "Other" in 168 hours between April and September 2023.
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import polars as pl

from afrr_shap.paths import ELIA_DIR

URL = "https://opendata.elia.be/api/explore/v2.1/catalog/datasets/ods201/records"
START, END = pd.Timestamp("2020-01-01"), pd.Timestamp("2026-11-01")


def fetch(first, last):
    """Hourly means (UTC) per fuel type in [first, last)."""
    query = urllib.parse.urlencode(
        {
            "select": "sum(generatedpower) as total, count(*) as quarters",
            "where": f"datetime >= '{first:%Y-%m-%dT%H:%M:%S+00:00}' and datetime < '{last:%Y-%m-%dT%H:%M:%S+00:00}'",
            "group_by": "date_format(datetime,'yyyy-MM-dd HH') as hour, fueltypeentsoe as fuel",
            "limit": 20000,
            "timezone": "UTC",
        }
    )
    request = urllib.request.Request(
        f"{URL}?{query}", headers={"User-Agent": "Mozilla/5.0"}
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                d = pd.DataFrame(json.load(r)["results"])
            # blanks add nothing to the sum but are counted, so they are zeros
            return d.assign(mw=d["total"] / d["quarters"])
        except OSError, ValueError:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def main(start_year=START.year):
    months = pd.date_range(f"{start_year}-01-01", END, freq="MS", inclusive="left")
    with ThreadPoolExecutor(4) as ex:
        frames = list(ex.map(lambda m: fetch(m, m + pd.offsets.MonthBegin(1)), months))
    long = pd.concat(frames)
    long["timestamp"] = pd.to_datetime(long["hour"], format="%Y-%m-%d %H", utc=True)
    wide = long.pivot(index="timestamp", columns="fuel", values="mw").sort_index()
    expected = pd.date_range(
        wide.index.min(), END.tz_localize("UTC"), freq="h", inclusive="left"
    )
    print(
        f"{len(wide)} hours, {len(expected.difference(wide.index))} missing, blanks {wide.isna().sum().to_dict()}"
    )
    for year, part in wide.groupby(wide.index.year):
        f = ELIA_DIR / f"year={year}" / "data.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        pl.from_pandas(part.reset_index()).write_parquet(f)
        print(f"{f}: {len(part)} rows, {part.index.min()} -> {part.index.max()}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
