"""Downloads the imbalance prices that Swissgrid (CH) and Transelectrica (RO) settle with, per quarter-hour.

    PYTHONPATH=src python scripts/official_prices_download.py        # both countries
    PYTHONPATH=src python scripts/official_prices_download.py RO     # one of them

preprocess_all.apply_official_prices uses them in place of ENTSO-E's prices (the reasons are listed there). Neither
operator allows passing the prices on without consent, so the output is not in the repository or in the data package.
Needs openpyxl (three of the Romanian files are xlsx) and the programs pdftotext and pdfinfo (package poppler-utils).

- CH, from January 2023: one zip file per past year and one XML file per month of the current year. BG-long and BG-short
  are the prices for long and short balance groups until December 2025, BG-AEP is the single price from January 2026
  (the files of July to December 2025 already list it for information). The labels are the starts of the quarter-hours
  with their UTC offset; ct/kWh is converted to EUR/MWh.
- RO, from October 2023: PDF tables with one column per day and one row per quarter-hour (1 to 92, 96 or 100 in elapsed
  time from local midnight), in RON/MWh. A quarter-hour has a single price, or one for deficit (short) and one for
  surplus (long). Every month was published several times, until about a year later. For each quarter-hour the newest
  document that has it is used, by the date on which the document was created. The page's link texts have typing errors,
  so month and kind of price are read from the document. The newest documents of February 2025 and 2026 end at 23:00;
  the last hour of these days comes from an older document (2025) or stays missing (2026).

The files as published are kept in data/raw/official_prices/{CH,RO}/ and not downloaded again; empty the folder for a
fresh download. Writes data/raw/official_prices/{CH,RO}.parquet: timestamp (UTC, period start), long, short (EUR/MWh for
CH, RON/MWh for RO).
"""

import html
import io
import re
import subprocess
import sys
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.parse import unquote_plus, urljoin

import numpy as np
import pandas as pd
import polars as pl

from afrr_shap.paths import OFFICIAL_PRICES_DIR

PAGES = {
    "CH": "https://www.swissgrid.ch/en/home/customers/topics/bgm/balance-energy.html",
    "RO": "https://www.transelectrica.ro/en/web/tel/rezultate-decontare-piata-de-echilibrare",
}
CT_PER_KWH_TO_EUR_PER_MWH = 10


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except OSError as ex:
            if attempt == 3 or getattr(ex, "code", 500) < 500:
                raise
            time.sleep(5 * (attempt + 1))


def original(country, url):
    """Content of a published file, from disk if an earlier run stored it. The id in the address makes the name unique."""
    file_id = re.search(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", url)[0]
    f = OFFICIAL_PRICES_DIR / country / file_id
    if not f.exists():
        body = fetch(url)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(body)
    return f


# --- Switzerland


def parse_swissgrid(xml):
    """Price series of one monthly file as {series name: Series in EUR/MWh}."""
    out = {}
    for s in ET.fromstring(xml).iter("timeSeries"):
        values = {
            v.findtext("TIME"): float(v.findtext("VALUE"))
            for v in s.iter("DATAVALUE")
            if v.findtext("VALUE")
        }
        index = pd.to_datetime(list(values), utc=True, format="ISO8601")
        out[s.findtext("Report_TS_Titel_en")] = (
            pd.Series(list(values.values()), index) * CT_PER_KWH_TO_EUR_PER_MWH
        )
    return out


def swissgrid():
    page = html.unescape(fetch(PAGES["CH"]).decode("utf-8", "replace"))
    links = {
        urljoin(PAGES["CH"], a)
        for a in re.findall(r'"([^"]+\.(?:zip|xml))"', page)
        if re.search(r"balance-energy-20\d\d\.zip|imbalance-energy-[\d-]+\.xml", a)
    }
    months = []
    for url in sorted(links):
        f = original("CH", url)
        if url.endswith(".xml"):
            months.append(f.read_bytes())
            continue
        with zipfile.ZipFile(f) as z:
            months += [z.read(n) for n in z.namelist() if n.endswith(".xml")]
    frames = []
    for month in months:
        s = parse_swissgrid(month)
        single = s.get("BG-AEP")
        frames.append(
            pd.DataFrame(
                {"long": s.get("BG-long", single), "short": s.get("BG-short", single)}
            )
        )
    return pd.concat(frames).sort_index()


# --- Romania

DATE = re.compile(r"(\d{1,2})[./](\d{1,2})[./](20\d\d)")
PRICE = re.compile(r"-?[\d.,]*\d[.,]\d\d")


def plain(text):
    """Lower case without diacritics."""
    text = unicodedata.normalize("NFKD", text)
    return text.encode("ascii", "ignore").decode().lower()


def kind_of(title):
    for word, kind in (("excedent", "surplus"), ("deficit", "deficit")):
        if word in title:
            return kind
    return "single" if "unic" in title else None


def number(text):
    """1.234,56 and 1,234.56 -> 1234.56"""
    return float(re.sub(r"[.,]", "", text[:-3]) + "." + text[-2:])


def parse_pdf(f):
    """(creation date, kind, {(day, interval): price}) of one Transelectrica PDF."""

    def run(*command):
        return subprocess.run(
            command, capture_output=True, text=True, check=True
        ).stdout

    created = re.search(r"CreationDate:\s*(\S+)", run("pdfinfo", "-isodates", str(f)))
    words = pd.read_csv(
        io.StringIO(run("pdftotext", "-tsv", str(f), "-")),
        sep="\t",
        quoting=3,
        keep_default_na=False,
    )
    words = words[words["level"] == 5]
    words = words.assign(right=words["left"] + words["width"])
    kind = kind_of(plain(" ".join(words["text"].head(60))))
    prices = {}
    for _, page in words.groupby("page_num"):
        dates = page[page["text"].str.fullmatch(DATE)]
        if dates.empty:
            continue
        # The header is the line with the most dates; the date of printing stands above it
        header = dates[dates["top"] == dates["top"].mode()[0]]
        left_edge = header["left"].min()
        labels = page[
            page["text"].str.fullmatch(r"(?:INT)?\d{1,3}")
            & (page["right"] < left_edge)
            & (page["top"] > header["top"].iloc[0])
        ]
        values = page[page["text"].str.fullmatch(PRICE)]
        if labels.empty or values.empty:
            continue
        # The columns are right-aligned
        column = np.abs(
            np.subtract.outer(values["right"].to_numpy(), header["right"].to_numpy())
        )
        row = np.abs(
            np.subtract.outer(values["top"].to_numpy(), labels["top"].to_numpy())
        )
        width = np.median(np.diff(np.sort(header["right"])))
        height = np.median(np.diff(np.sort(labels["top"])))
        if (column.min(axis=1) > width / 2).any() or (
            row.min(axis=1) > height / 2
        ).any():
            raise ValueError(f"{f}: a price stands outside the table")
        for text, c, r in zip(
            values["text"], column.argmin(axis=1), row.argmin(axis=1), strict=True
        ):
            day = DATE.fullmatch(header["text"].iloc[c])
            interval = int(labels["text"].iloc[r].removeprefix("INT"))
            prices[(int(day[3]), int(day[2]), int(day[1])), interval] = number(text)
    return pd.to_datetime(created[1], utc=True), kind, prices


def parse_xlsx(f):
    """The same for one of the few xlsx files."""
    import openpyxl

    book = openpyxl.load_workbook(io.BytesIO(f.read_bytes()), data_only=True)
    rows = list(book.worksheets[0].iter_rows(values_only=True))
    title = " ".join(str(c) for r in rows[:6] for c in r if isinstance(c, str))
    n = next(i for i, r in enumerate(rows) if r[0] == "Interval/Data")
    days = []  # the header has dates or text such as 01.11.2024
    for d in rows[n][1:]:
        text = DATE.fullmatch(d) if isinstance(d, str) else None
        if text:
            days.append((int(text[3]), int(text[2]), int(text[1])))
        else:
            days.append((d.year, d.month, d.day) if d else None)
    prices = {}
    for r in rows[n + 1 :]:
        if r[0] is None:
            continue
        interval = int(float(str(r[0]).removeprefix("INT")))
        for day, price in zip(days, r[1:], strict=True):
            if day and isinstance(price, int | float):
                prices[day, interval] = float(price)
    created = pd.Timestamp(book.properties.created, tz="UTC")
    return created, kind_of(plain(title)), prices


def newest(documents):
    """One row per quarter-hour from the (created, kind, prices) of all documents. A quarter-hour that changed between a
    single price and a deficit and surplus price has the form of the newer document."""
    rows = [
        (*key, kind, created, price)
        for created, kind, prices in documents
        for key, price in prices.items()
    ]
    d = pd.DataFrame(rows, columns=["day", "interval", "kind", "created", "price"])
    key = ["day", "interval", "kind"]
    d = d.sort_values("created").drop_duplicates(key, keep="last")
    d = d.set_index(key).unstack("kind")
    kinds = ["single", "deficit", "surplus"]
    price = d["price"].reindex(columns=kinds)
    created = d["created"].reindex(columns=kinds)
    created = created.apply(lambda c: pd.to_datetime(c, utc=True).dt.floor("D"))
    dual_created = created[["deficit", "surplus"]].max(axis=1)
    # The documents of one release are created on the same day, or a few days apart
    single = price["single"].notna() & ~(
        dual_created > created["single"] + pd.Timedelta(days=7)
    )
    out = pd.DataFrame(
        {
            "long": price["single"].where(single, price["surplus"]),
            "short": price["single"].where(single, price["deficit"]),
        }
    )
    midnight = {
        day: pd.Timestamp(*day, tz="Europe/Bucharest").tz_convert("UTC")
        for day in out.index.unique("day")
    }
    out.index = pd.DatetimeIndex(
        [midnight[day] + pd.Timedelta(minutes=15 * (i - 1)) for day, i in out.index]
    )
    return out.sort_index()


def transelectrica():
    page = html.unescape(fetch(PAGES["RO"]).decode("utf-8", "replace"))
    # Only the path of a link is used: a few point to a host that does not exist ("http://documents/...")
    links = [
        a
        for a in re.findall(r'href="[^"]*/(documents/\d[^"]+)"', page)
        if re.search(r"pret|final unic|deficit|excedent", plain(unquote_plus(a)))
    ]

    def document(link):
        url = urljoin(PAGES["RO"], f"/{link}")
        try:
            f = original("RO", url)
        except (
            HTTPError
        ):  # two links ask for a version of the document that does not exist
            f = original("RO", url.split("?")[0])
        start = f.read_bytes()[:4]
        if start == b"%PDF":
            return parse_pdf(f)
        if start[:2] == b"PK":
            return parse_xlsx(f)
        raise ValueError(f"{link} is neither PDF nor xlsx")

    with ThreadPoolExecutor(4) as ex:
        documents = list(ex.map(document, dict.fromkeys(links)))
    print(f"RO: {len(documents)} documents")
    return newest(documents)


SOURCES = {"CH": swissgrid, "RO": transelectrica}


def main(countries=None, out=OFFICIAL_PRICES_DIR):
    for cc in countries or SOURCES:
        prices = SOURCES[cc]()
        prices = prices[~prices.index.duplicated()].dropna(how="all").sort_index()
        prices = pl.from_pandas(prices.rename_axis("timestamp").reset_index())
        prices = prices.with_columns(
            pl.col("timestamp").cast(pl.Datetime("us", "UTC")),
            pl.col("long", "short").cast(pl.Float64),
        )
        out.mkdir(parents=True, exist_ok=True)
        prices.write_parquet(out / f"{cc}.parquet")
        print(
            f"{out / cc}.parquet: {len(prices)} rows, {prices['timestamp'].min()} -> {prices['timestamp'].max()}"
        )


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else None)
