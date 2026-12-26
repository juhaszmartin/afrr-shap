"""Downloads the German TSOs' quality-assured imbalance price (reBAP) and system balance (NRV-Saldo), per quarter-hour.

    PYTHONPATH=src python scripts/netztransparenz_download.py          # years that are not on disk, and the current one
    PYTHONPATH=src python scripts/netztransparenz_download.py 2025     # re-download from this year on

ENTSO-E's DE data are not the settled values everywhere (compared per quarter-hour on 2026-12-24, 22 Jun 2022 - Nov 2026,
experiments/data_check/targets_vs_operators.py):
- price: 82-85 % of the quarter-hours of Jun and Jul 2022 (mean gap 25-27 EUR/MWh) and 7-9 % of those of Jun and Jul 2025
  (mean gap 2-4 EUR/MWh) are equal to the final price, > 99.7 % in all other settled months;
- volume: until October 2025 the operational balance (r 0.99 with the quality-assured one, mean gap 2-14 of about 85 MWh),
  with one wrong value (15 Feb 2024 10:30 UTC: 8,372 MWh against 68).
So DE is read from here (preprocess_all.SETTLEMENT_SOURCES), and from ENTSO-E only where this source has no value: the last
one or two months, which appear here after the 20th working day of the following month. The balance is also missing here from
1 Mar to 31 May 2022, before the forecasting sample starts (preprocess_all.SETTLEMENT_START), and on ENTSO-E as well.

Source: the CSV button of the two pages below (public, no login). The request is the page's own configuration, base64.

Writes data/raw/netztransparenz/year=YYYY/data.parquet (UTC years): timestamp (period start), rebap (EUR/MWh; equal for
both directions), balance_mw (+ = the system is short and needs positive balancing energy).
"""

import base64
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import polars as pl

from afrr_shap.paths import NETZTRANSPARENZ_DIR

SITE = "https://www.netztransparenz.de"
PRICE_PAGE = "/en/Balancing-Capacity/Imbalance-price/Uniform-imbalance-price-reBAP"
BALANCE_PAGE = (
    "/en/Balancing-Capacity/GCC-and-LFC-Area-balance/GCC-balance-quarter-hourly"
)
START_YEAR = 2019


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def page_config(page, title):
    """The page's download configuration whose title contains `title`."""
    text = fetch(SITE + page).decode("utf-8", errors="replace")
    mark = "const downloadHandlerConfig = "
    at = text.find(mark)
    while at >= 0:
        config = json.JSONDecoder().raw_decode(text[at + len(mark) :])[0]
        if title in config["Settings"]["Title"].lower():
            return config
        at = text.find(mark, at + 1)
    raise ValueError(f"no download for '{title}' on {page}")


def fetch_year(config, year):
    request = {
        "LocalFrom": f"{year}-01-01",
        "LocalTo": min(date(year + 1, 1, 1), date.today()).isoformat(),
        "ResultTimeZone": "utc",
        "Settings": config["Settings"],
    }
    code = base64.b64encode(json.dumps(request, separators=(",", ":")).encode())
    return fetch(
        SITE
        + config["CsvDownloadApiRoute"]
        + "?request="
        + urllib.parse.quote(code.decode())
    )


def _table(raw):
    d = pd.read_csv(io.BytesIO(raw), sep=";", encoding="utf-8-sig", dtype=str)
    day = d["Datum"] + " " + d["von"]
    iso = d["Datum"].str.match(r"\d{4}-").all()
    fmt = "%Y-%m-%d %H:%M" if iso else "%d.%m.%Y %H:%M"
    return d, pd.to_datetime(day, format=fmt, utc=True)


def _number(s):
    """German number format; "N.A." marks quarter-hours that are not published yet."""
    s = s.where(s != "N.A.")
    return pd.to_numeric(
        s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    )


def parse_price(raw):
    """reBAP file: one column per direction (equal since the uniform price)."""
    d, ts = _table(raw)
    short, long = _number(d["reBAP unterdeckt"]), _number(d["reBAP ueberdeckt"])
    if not short.equals(long):
        raise ValueError("reBAP differs between the directions")
    return pd.DataFrame({"timestamp": ts, "rebap": short})


def parse_balance(raw):
    """NRV-Saldo file: decimal points, MW."""
    d, ts = _table(raw)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "balance_mw": pd.to_numeric(d["Deutschland"], errors="coerce"),
        }
    )


def main(start=None):
    this_year = date.today().year
    years = [
        y
        for y in range(int(start) if start else START_YEAR, this_year + 1)
        if start
        or y == this_year
        or not (NETZTRANSPARENZ_DIR / f"year={y}" / "data.parquet").exists()
    ]
    price = page_config(PRICE_PAGE, "rebap")
    balance = page_config(BALANCE_PAGE, "qualit")
    with ThreadPoolExecutor(4) as ex:
        prices = ex.map(lambda y: parse_price(fetch_year(price, y)), years)
        balances = ex.map(lambda y: parse_balance(fetch_year(balance, y)), years)
        frames = [
            p.merge(b, on="timestamp", how="outer")
            for p, b in zip(prices, balances, strict=True)
        ]
    new = pd.concat(frames).dropna(how="all", subset=["rebap", "balance_mw"])
    # a request covers a local year, so the hour before the UTC year change comes with the next file
    for y, part in new.groupby(new["timestamp"].dt.year):
        f = NETZTRANSPARENZ_DIR / f"year={y}" / "data.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            old = pd.read_parquet(f)
            part = pd.concat([old[~old["timestamp"].isin(part["timestamp"])], part])
        part = part.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
        pl.from_pandas(part).write_parquet(f)
        print(
            f"{f}: {len(part)} rows, {part['timestamp'].min()} -> {part['timestamp'].max()}, "
            f"missing {part[['rebap', 'balance_mw']].isna().sum().to_dict()}"
        )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
