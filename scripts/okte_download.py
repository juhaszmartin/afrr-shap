"""Downloads OKTE's (Slovak settlement operator) system imbalance and imbalance prices, per quarter-hour.

    PYTHONPATH=src python scripts/okte_download.py              # START to END, months already final on disk are skipped
    PYTHONPATH=src python scripts/okte_download.py 2026-08      # re-download from this month on

ENTSO-E's SK imbalance data are not the settled values in many months (compared per quarter-hour on 2026-12-24):
- volume, Apr 2021 - Jun 2024: another quantity (correlation 0.5-0.97 with OKTE's system imbalance, about 1.5 x as large);
- volume, 36 days of 2024-25: 0; Nov 2024, May 2025, Mar, Jun and Jul 2026: wrong for part of the month;
- price, from May 2023: not the price at which balance responsible parties are settled (isp) but, in the first half of
  2024, the marginal price of balancing energy and, from Jul 2024, OKTE's "system imbalance price" (sipr);
- preliminary values that were never replaced (19 Jan 2026 19:45 UTC: 25,907.54 against a final sipr of 151.16 EUR/MWh).
So the SK imbalance price and volume are read from here (preprocess_all.OKTE_SOURCES).

The settlement price follows OKTE's operating rules (part 10B): with the system short, the highest of the balancing energy
prices and 1.5 x the day-ahead and intraday prices; with the system long, the lowest of the balancing energy, day-ahead
and intraday prices. In the data the factor 1.5 binds until 31 Aug 2025 and is gone from 1 Sep 2025; from Dec 2021 to
Apr 2023 the price is exactly 1.5 x day-ahead in most short periods.

Source: https://iszo.okte.sk/api/v1/SystemImbalance?dateFrom=..&dateTo=..&evaluationType=.. (public, no key).
The final settlement appears about two months after delivery; until then the monthly and then the daily one is used.
Periods count elapsed quarter-hours from local midnight (Europe/Bratislava), 92 or 100 on DST days.

Writes data/raw/okte/year=YYYY/data.parquet: timestamp (UTC, period start), isp (imbalance settlement price, EUR/MWh),
sipr (system imbalance price, from 1 Jul 2024), si (system imbalance, MWh, + = surplus), evaluation (final, monthly or
regulardaily).
"""

import calendar
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import polars as pl

from afrr_shap.paths import OKTE_DIR

URL = "https://iszo.okte.sk/api/v1/SystemImbalance?dateFrom={}&dateTo={}&evaluationType={}"
START, END = (2019, 1), (2026, 12)
EVALUATIONS = ("final", "monthly", "regulardaily")  # best first


def fetch(first, last, evaluation):
    req = urllib.request.Request(
        URL.format(first, last, evaluation), headers={"User-Agent": "Mozilla/5.0"}
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except OSError, ValueError:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def parse(days, evaluation):
    """Rows (timestamp, isp, sipr, si, evaluation) of the API's list of days."""
    rows = []
    for d in days:
        midnight = pd.Timestamp(d["date"][:10], tz="Europe/Bratislava").tz_convert(
            "UTC"
        )
        rows += [
            (
                midnight + pd.Timedelta(minutes=15 * (p["period"] - 1)),
                p["isp"],
                p["sipr"],
                p["si"],
                evaluation,
            )
            for p in d["periods"]
        ]
    return pd.DataFrame(rows, columns=["timestamp", "isp", "sipr", "si", "evaluation"])


def fetch_month(ym):
    """The month's days, each in the best evaluation that exists for it."""
    y, m = ym
    first = date(y, m, 1)
    last = min(
        date(y, m, calendar.monthrange(y, m)[1]), date.today() - timedelta(days=1)
    )
    if last < first:
        return parse([], "")
    out, missing = [], {str(first + timedelta(days=i)) for i in range(last.day)}
    for e in EVALUATIONS:
        days = [d for d in fetch(first, last, e) if d["date"][:10] in missing]
        if days:
            out.append(parse(days, e))
        missing -= {d["date"][:10] for d in days}
        if not missing:
            break
    return pd.concat(out) if out else parse([], "")


def main(start=None):
    months = [
        (y, m)
        for y in range(START[0], END[0] + 1)
        for m in range(1, 13)
        if START <= (y, m) <= END
    ]
    done = set()
    for f in OKTE_DIR.glob("year=*/data.parquet"):
        d = pd.read_parquet(f, columns=["timestamp", "evaluation"])
        local = d["timestamp"].dt.tz_convert("Europe/Bratislava").dt.strftime("%Y-%m")
        done |= {
            tuple(map(int, k.split("-")))
            for k, final in (d["evaluation"] == "final").groupby(local).all().items()
            if final
        }
    if start:
        todo = [ym for ym in months if ym >= tuple(map(int, start.split("-")))]
    else:
        todo = [ym for ym in months if ym not in done]
    print(f"{len(todo)} months to download")
    with ThreadPoolExecutor(3) as ex:
        new = [f for f in ex.map(fetch_month, todo) if len(f)]
    if not new:
        return
    new = pd.concat(new)
    for c in ("isp", "sipr", "si"):
        new[c] = pd.to_numeric(new[c], errors="coerce").astype("float64")
    for year, part in new.groupby(new["timestamp"].dt.year):
        f = OKTE_DIR / f"year={year}" / "data.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            old = pd.read_parquet(f)
            part = pd.concat([old[~old["timestamp"].isin(part["timestamp"])], part])
        part = part.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
        pl.from_pandas(part).write_parquet(f)
        print(
            f"{f}: {len(part)} rows, {part['timestamp'].min()} -> {part['timestamp'].max()}, "
            f"{part['evaluation'].value_counts().to_dict()}"
        )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
