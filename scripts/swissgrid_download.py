"""Downloads Swissgrid's Energieuebersicht (energy overview of the Swiss control block) and stores the measured
consumption per quarter-hour.

    python scripts/swissgrid_download.py            # every year START..END that is not on disk
    python scripts/swissgrid_download.py 2026       # re-download the named years

Needs openpyxl (xlsx, 2020 on) and xlrd (xls, 2019).

ENTSO-E's CH actual load is Swissgrid's "Summe verbrauchte Energie Regelblock Schweiz" (r = 1.000 on days where both
are measurements), but on ENTSO-E it is 1 h late in 2019 - Aug 2021 and Sep 2023 - Dec 2024 and is a copy of the load
forecast from Sep 2021 to Dec 2022, so the CH actual load is read from here (preprocess_all.SWISSGRID_SOURCES).

Sheet Zeitreihen0h15 holds consecutive quarter-hours from local midnight of 1 January (the DST hours in order). The
first label is 00:15 (end of the quarter) in most years and 00:00 (start) in some; rows are therefore placed by their
position from local midnight of 1 January. Writes data/raw/swissgrid/year=YYYY/data.parquet: timestamp (UTC, period
start), consumption_mw (total consumption of the control block), end_use_mw (end-user consumption), both MW.
"""

import sys
import urllib.request

import pandas as pd
import polars as pl

from afrr_shap.paths import SWISSGRID_DIR

URL = "https://www.swissgrid.ch/content/dam/dataimport/energy-statistic/EnergieUebersichtCH-{}.{}"
START, END = 2019, 2026


def fetch(year):
    for ext in ("xlsx", "xls"):
        req = urllib.request.Request(
            URL.format(year, ext), headers={"User-Agent": "Mozilla/5.0"}
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
        except OSError:
            continue
        if body[:2] in (b"PK", b"\xd0\xcf"):  # zip (xlsx) or OLE2 (xls)
            return body, ext
    raise RuntimeError(f"no Energieuebersicht for {year}")


def parse(body, ext, year):
    import io

    engine = "openpyxl" if ext == "xlsx" else "xlrd"
    raw = pd.read_excel(
        io.BytesIO(body),
        sheet_name="Zeitreihen0h15",
        header=None,
        engine=engine,
        usecols=[0, 1, 3],
    )
    raw = raw.iloc[2:].dropna(subset=[0])  # two header rows (name, unit)
    end_use = pd.to_numeric(raw[1], errors="coerce").to_numpy()
    total = pd.to_numeric(raw[3], errors="coerce").to_numpy()
    start = pd.Timestamp(f"{year}-01-01", tz="Europe/Zurich").tz_convert("UTC")
    ts = start + pd.to_timedelta([15 * i for i in range(len(raw))], unit="min")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "consumption_mw": total * 4 / 1000,
            "end_use_mw": end_use * 4 / 1000,
        }  # kWh per 15 min -> MW
    )


def main(years):
    for year in years:
        f = SWISSGRID_DIR / f"year={year}" / "data.parquet"
        body, ext = fetch(year)
        df = parse(body, ext, year)
        f.parent.mkdir(parents=True, exist_ok=True)
        pl.from_pandas(df).write_parquet(f)
        print(f"{f}: {len(df)} rows, {df.timestamp.min()} -> {df.timestamp.max()}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main([int(y) for y in sys.argv[1].split(",")])
    else:
        main(
            [
                y
                for y in range(START, END + 1)
                if not (SWISSGRID_DIR / f"year={y}" / "data.parquet").exists()
            ]
        )
