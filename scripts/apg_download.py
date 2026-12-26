"""Downloads APG's (Austrian TSO) settled imbalance price and control area balance, per quarter-hour from 2019 on.

    PYTHONPATH=src python scripts/apg_download.py               # what is not on disk, and all days that are not final yet
    PYTHONPATH=src python scripts/apg_download.py 2026-10-01    # re-download from this day on

ENTSO-E keeps the first published AT values where APG later settles others (compared per quarter-hour on 2026-12-24):
- price: 3-73 % of the quarter-hours are equal in Feb, Apr, May and Aug-Dec 2019, Jan and Mar 2020, Jun and Jul 2022
  (mean gap 3-53 EUR/MWh, largest in June 2022, the month Austria joined PICASSO) and 31-45 % in Feb, Jun and Nov 2025
  and Oct 2026 (mean gap 5-10, largest 1,714 EUR/MWh);
- volume: missing in July 2022; other values in Jun-Sep 2020, Jun 2021, Jun, Nov and Dec 2022, Jan 2023, Jul 2024,
  Jul-Sep 2025, Mar and Nov 2026, among others (r 0.66 in June 2022, 0.76 in Sep 2020).
All other months are equal up to rounding. So AT is read from here (preprocess_all.SETTLEMENT_SOURCES).

Sources (public, no key):
- from 2023: https://transparency.apg.at/api/v1/{AE|DRZ}/Data/English/PT15M/{day}T000000/{next day}T000000, one day per
  request. AE is the imbalance price (EUR/MWh), DRZ the control area balance (MW, + = surplus). Labels are local time;
  on the day the clocks go back the repeated hour is labelled 2A and 2B;
- 2019-2022: the yearly files behind "Historical values" on the pages in HISTORY.

Writes data/raw/apg/year=YYYY/data.parquet (UTC years): timestamp (period start), price, balance_mw, final.
"""

import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import polars as pl

from afrr_shap.paths import APG_DIR

URL = "https://transparency.apg.at/api/v1/{}/Data/English/PT15M/{}T000000/{}T000000"
START = date(2023, 1, 1)
PAGES = "https://markt.apg.at/en/transparency/balancing/"
# Yearly files: output column -> (page with the link, column of the file)
HISTORY = {
    "price": ("imbalance-prices/", "Price final [EUR/MWh]"),
    "balance_mw": ("total-imbalance/", "Imbalance (settlement values) [MW]"),
}
HISTORY_YEARS = range(2019, 2023)


def download(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))


def fetch(endpoint, day):
    return json.loads(download(URL.format(endpoint, day, day + timedelta(days=1))))


def parse(body):
    """(series indexed by UTC period start, True if the response says that its values are final)."""
    data = body["ResponseData"]
    rows = [(r["DF"], r["TF"], r["V"][0]["V"]) for r in data["ValueRows"]]
    d = pd.DataFrame(rows, columns=["day", "time", "value"])
    first_pass = ~d["time"].str.startswith("2B")
    label = d["time"].str.replace("2A", "02", regex=False)
    label = label.str.replace("2B", "02", regex=False)
    local = pd.to_datetime(d["day"] + " " + label, format="%d.%m.%Y %H:%M")
    ts = local.dt.tz_localize("Europe/Vienna", ambiguous=first_pass.to_numpy())
    s = pd.Series(
        d["value"].astype("float64").to_numpy(), index=ts.dt.tz_convert("UTC")
    )
    quality = data["ConfigurationData"].get("ResponseTimeSeriesQuality_InternalName")
    return s, quality == "Final"


def fetch_day(day):
    """Price and balance of one local day. Only the price response says whether it is final; both are revised together."""
    price, final = parse(fetch("AE", day))
    balance, _ = parse(fetch("DRZ", day))
    out = pd.DataFrame({"price": price, "balance_mw": balance})
    out["final"] = final
    return out.rename_axis("timestamp").reset_index()


def parse_history(raw, year, column):
    """One column of a yearly file, indexed by UTC period start. The rows are the quarter-hours of the local year in
    order, so the repeated hour in autumn needs no label."""
    d = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    midnight = lambda y: pd.Timestamp(f"{y}-01-01", tz="Europe/Vienna")
    ts = pd.date_range(
        midnight(year), midnight(year + 1), freq="15min", inclusive="left"
    )
    label = d.iloc[:, 0].str.replace(r"2[AB]:", "02:", regex=True).str[-8:-3]
    if len(d) != len(ts) or (label.to_numpy() != ts.strftime("%H:%M")).any():
        raise ValueError(f"unexpected rows in the APG file for {year}")
    return pd.Series(d[column].to_numpy(dtype="float64"), index=ts.tz_convert("UTC"))


def fetch_history():
    columns = {}
    for name, (page, column) in HISTORY.items():
        text = download(PAGES + page).decode("utf-8", errors="replace")
        link = re.search(r'href="([^"]+\.zip)"', text).group(1)
        outer = zipfile.ZipFile(io.BytesIO(download(link)))
        years = []
        for y in HISTORY_YEARS:
            end = f"Export_M15_{y}_English.zip"
            inner_name = next(n for n in outer.namelist() if n.endswith(end))
            inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
            years.append(parse_history(inner.read(inner.namelist()[0]), y, column))
        columns[name] = pd.concat(years)
    return (
        pd.DataFrame(columns).assign(final=True).rename_axis("timestamp").reset_index()
    )


def main(start=None):
    first = date.fromisoformat(start) if start else START
    days = [first + timedelta(days=i) for i in range((date.today() - first).days)]
    if not start:
        done = set()
        for f in APG_DIR.glob("year=*/data.parquet"):
            d = pd.read_parquet(f, columns=["timestamp", "final"])
            local = d["timestamp"].dt.tz_convert("Europe/Vienna").dt.date
            done |= {k for k, v in d["final"].groupby(local).all().items() if v}
        days = [d for d in days if d not in done]
    print(f"{len(days)} days to download", flush=True)
    with ThreadPoolExecutor(4) as ex:
        frames = [f for f in ex.map(fetch_day, days) if len(f)]
    if not (APG_DIR / f"year={HISTORY_YEARS[0]}" / "data.parquet").exists():
        frames.append(fetch_history())
    if not frames:
        return
    new = pd.concat(frames)
    for y, part in new.groupby(new["timestamp"].dt.year):
        f = APG_DIR / f"year={y}" / "data.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            old = pd.read_parquet(f)
            part = pd.concat([old[~old["timestamp"].isin(part["timestamp"])], part])
        part = part.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
        pl.from_pandas(part).write_parquet(f)
        print(
            f"{f}: {len(part)} rows, {part['timestamp'].min()} -> {part['timestamp'].max()}, "
            f"final {part['final'].mean():.1%}"
        )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
