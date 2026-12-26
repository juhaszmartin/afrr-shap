"""Reads the Slovenian balancing volumes published by Borzen, the settlement operator, per quarter-hour.

    PYTHONPATH=src python scripts/borzen_import.py FOLDER     # FOLDER holds vol_YYYY-MM.json, one local month per file

ENTSO-E's SI imbalance volume changes its meaning (compared per quarter-hour on 2026-12-24). With W = the total balancing
energy activated to balance the imbalances (Borzen's "Wizr") and INC = imbalance netting (IGCC), it is
- about -(W + INC) from April 2021 to December 2023 (median gap 1.3-4.4 MWh), closer to -W in early 2021;
- exactly -W from January 2024 to June 2026, except for -(W - INC) in November 2025 and -(W + INC) in May 2026;
- about -(W + aFRR + mFRR) since the accession to PICASSO on 1 July 2026, 40 % larger than -W.
W is the settlement quantity for the whole period, and its sign fits the direction of the price at least as often in every
year (79 against 75 % of the quarter-hours in 2021, 89 against 84 % in 2023). So the SI volume is -W from here
(preprocess_all.SETTLEMENT_SOURCES), and ENTSO-E's values are not used from July 2026 on (preprocess_all.BAD_DATA).

Source: the data behind the chart of https://ot.borzen.si/en/Home/Market-data/Balancing-volumes-and-values, public. January
2021 to October 2026 were saved on 2026-12-24. Since then the data service answers requests from a script with 401, so the
months have to be saved in a browser. For every month:
- Open the page with the browser's developer tools (tab Network) and show the month in the chart.
- The chart sends a POST request to MarketDataService.asmx/GetAmountDeviationChrat (spelled like this). The parameters of
  our requests, here for January 2021, were:
      {"data": {"DateFrom": "2021-01-01T00:00:00", "DateTo": "2021-02-01T00:00:00", "Aggregation": "Interval",
                "StatusBO": 1, "Chart": "", "Series": ["Wpoz_Q", "Wneg_Q", "aFRR_Q", "naFRR_Q", "mFRR_Q", "nmFRR_Q",
                "INCpoz_Q", "INCneg_Q"]}}
- Save its answer as FOLDER/vol_2021-01.json. All eight series must be in it, per quarter-hour ("Interval").
Without these files the other 19 countries can still be processed: scripts/preprocess_all.py AT,BE,...

Writes data/raw/borzen/year=YYYY/data.parquet (UTC years): timestamp (period start), activated_mwh (W, + = the system was
short and needed energy), netting_mwh (INC, same sign), afrr_mwh, mfrr_mwh (realised by Slovenian providers), status
(settlement round: Draft, BO1, BO2 or BO3).
"""

import json
import sys
from pathlib import Path

import pandas as pd
import polars as pl

from afrr_shap.paths import BORZEN_DIR

SUMS = {
    "activated_mwh": ("Wpoz_Q", "Wneg_Q"),
    "netting_mwh": ("INCpoz_Q", "INCneg_Q"),
    "afrr_mwh": ("aFRR_Q", "naFRR_Q"),
    "mfrr_mwh": ("mFRR_Q", "nmFRR_Q"),
}


def read(f):
    """The series in a saved file: the answer of the service, which holds them as text in "d", or only the series."""
    data = json.loads(f.read_text())
    return json.loads(data["d"]) if isinstance(data, dict) else data


def parse(series, month):
    """One local month (YYYY-MM). The service returns every period in order, on local clock labels, plus the day after the
    month; the October hour appears twice and the March hour is missing, so the labels are checked against the UTC index."""
    data = {s["HeaderName"]: s["data"] for s in series}
    rows = {
        name: [d for d in data[name] if d["Date"].startswith(month)]
        for pair in SUMS.values()
        for name in pair
    }
    start = pd.Timestamp(f"{month}-01", tz="Europe/Ljubljana")
    index = pd.date_range(
        start, start + pd.offsets.MonthBegin(1), freq="15min", inclusive="left"
    )
    labels = list(index.strftime("%Y-%m-%dT%H:%M:%S"))
    for name, values in rows.items():
        if [d["Date"] for d in values] != labels:
            raise ValueError(f"{month} {name}: periods missing or out of order")
    out = pd.DataFrame({"timestamp": index.tz_convert("UTC")})
    for column, pair in SUMS.items():
        out[column] = sum(
            pd.Series([d["Value"] for d in rows[name]], dtype=float) for name in pair
        )
    out["status"] = [d["StatusBO"] for d in rows["Wpoz_Q"]]
    return out


def main(folder):
    files = sorted(Path(folder).glob("vol_*.json"))
    if not files:
        raise SystemExit(f"no vol_YYYY-MM.json in {folder}")
    new = pd.concat([parse(read(f), f.stem[4:]) for f in files])
    # a file covers a local month, so the last hour before the UTC year change comes with January
    for y, part in new.groupby(new["timestamp"].dt.year):
        f = BORZEN_DIR / f"year={y}" / "data.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            old = pd.read_parquet(f)
            part = pd.concat([old[~old["timestamp"].isin(part["timestamp"])], part])
        part = part.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
        pl.from_pandas(part).write_parquet(f)
        print(
            f"{f}: {len(part)} rows, {part['timestamp'].min()} -> {part['timestamp'].max()}, "
            f"status {part['status'].value_counts().to_dict()}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
