"""Downloads EMS's (Serbian TSO) own balancing data: final settlement price, activated aFRR/mFRR/emergency energy and
IGCC exchange, per hour (until 2024) or quarter-hour (from 2025).

    python scripts/ems_download.py              # START to END, days already on disk are skipped
    python scripts/ems_download.py 2026-01-01   # re-download from this day on (EMS may still revise recent days)

ENTSO-E serves EMS's preliminary RS imbalance prices for several months (Mar, Jul, Sep-Nov 2025; Jul-Nov 2026, MAE
18-40 EUR/MWh against EMS's final price), so the RS imbalance price is read from here (preprocess_all.EMS_SOURCES).
Source: https://transparency.ems.rs/balancing_objava/get_data.php?final=1&day=YYYY-MM-DD (public, no key).
Rows are numbered from local midnight (Europe/Belgrade): QUARTER 1..92/96/100 in elapsed time (from 2025), HOUR by
the wall clock before (3 is skipped on the spring DST day and repeated in autumn), so hourly rows are placed by their
position in the day. Days without a final version (some first days of a month, the most recent days) are stored with
the preliminary values and final = 0.

Writes data/raw/ems/year=YYYY/data.parquet: timestamp (UTC, period start), price (EUR/MWh, PRICE_SETTLEMENT),
afrr, mfrr, emergency (MWh, + = upward), igcc_in, igcc_out (MWh), final (1 = final settlement).
"""

import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pandas as pd
import polars as pl

from afrr_shap.paths import EMS_DIR

URL = "https://transparency.ems.rs/balancing_objava/get_data.php?final={}&day={}"
START, END = datetime(2021, 1, 1, tzinfo=UTC), datetime(2026, 12, 16, tzinfo=UTC)
FIELDS = {
    "PRICE_SETTLEMENT": "price",
    "ENERGY_S": "afrr",
    "ENERGY_T": "mfrr",
    "ENERGY_H": "emergency",
    "EXCHANGE_SMM_TO_EMS": "igcc_in",
    "EXCHANGE_EMS_TO_SMM": "igcc_out",
    "FINAL": "final",
}


def fetch_day(day):
    """The final settlement, or the preliminary one where EMS has no final version (the first day of some months,
    and the most recent days)."""
    d = fetch(day, 1)
    return d if len(d) else fetch(day, 0)


def fetch(day, final):
    req = urllib.request.Request(
        URL.format(final, day), headers={"User-Agent": "Mozilla/5.0"}
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                rows = json.loads(r.read() or b"[]") or []
            break
        except OSError, ValueError:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows).sort_values("ID")
    midnight = pd.Timestamp(day, tz="Europe/Belgrade").tz_convert("UTC")
    if "QUARTER" in d and d["QUARTER"].notna().all():
        # QUARTER counts elapsed quarter-hours from local midnight (92 or 100 on DST days)
        offset = pd.to_timedelta((d["QUARTER"].astype(int) - 1) * 15, unit="min")
    else:
        # HOUR is the wall-clock hour (3 is skipped in spring and repeated in autumn): use the row position
        offset = pd.to_timedelta([60 * i for i in range(len(d))], unit="min")
    out = pd.DataFrame({"timestamp": midnight + offset})
    for src, dst in FIELDS.items():
        out[dst] = pd.to_numeric(d.get(src), errors="coerce")
    return out


def main(start=None):
    days = pd.date_range(START.date(), (END - pd.Timedelta(days=1)).date(), freq="D")
    have = set()
    for f in EMS_DIR.glob("year=*/data.parquet"):
        have |= set(
            pd.read_parquet(f, columns=["timestamp"])["timestamp"]
            .dt.tz_convert("Europe/Belgrade")
            .dt.strftime("%Y-%m-%d")
        )
    todo = [
        d.strftime("%Y-%m-%d")
        for d in days
        if (start and d >= pd.Timestamp(start)) or d.strftime("%Y-%m-%d") not in have
    ]
    print(f"{len(todo)} days to download")
    with ThreadPoolExecutor(4) as ex:
        new = [f for f in ex.map(fetch_day, todo) if len(f)]
    if not new:
        return
    new = pd.concat(new)
    for year, part in new.groupby(new["timestamp"].dt.year):
        f = EMS_DIR / f"year={year}" / "data.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            old = pd.read_parquet(f)
            part = pd.concat([old[~old["timestamp"].isin(part["timestamp"])], part])
        part = part.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
        pl.from_pandas(part).write_parquet(f)
        print(
            f"{f}: {len(part)} rows, {part['timestamp'].min()} -> {part['timestamp'].max()}"
        )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
