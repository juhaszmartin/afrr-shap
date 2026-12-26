"""Activated balancing energy prices (A84) parsed from the raw XML with every <Period> of every <TimeSeries>.

entsoe-py 0.8.1 (_parse_activated_balancing_energy_prices_timeseries) reads only the first <Period> of each
TimeSeries. TSOs that publish one Period per block of activation (e.g. MAVIR since Oct 2026) then lose most of their
values. Output format equals entsoe-py's: index timestamp (UTC), columns Price, Direction, ReserveType; curve A03 values
hold until the next position (as entsoe-py's ffill within a Period)."""

import io
import xml.etree.ElementTree as etree
import zipfile
from functools import cache

import entsoe_client
import pandas as pd
from entsoe.exceptions import NoMatchingDataError

DIR = {"A01": "Up", "A02": "Down"}
RES = {"A95": "FCR", "A96": "aFRR", "A97": "mFRR", "A98": "RR"}
KEEP_MRID = False  # set True to see which of several published series a row comes from
DE_AREAS = ["DE_50HZ", "DE_AMPRION", "DE_TENNET", "DE_TRANSNET"]


@cache
def raw():
    return entsoe_client.RawClient(**entsoe_client.options())


def _docs(body):
    if isinstance(body, str):
        body = body.encode()
    if body[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(body))
        return [z.read(n) for n in z.namelist() if n.endswith(".xml")]
    return [body]


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def parse(body):
    rows = []
    for doc in _docs(body):
        root = etree.fromstring(doc)
        for ts in root:
            if _local(ts.tag) != "TimeSeries":
                continue
            f = {_local(c.tag): c for c in ts}
            direction = DIR[f["flowDirection.direction"].text]
            reserve = RES[f["businessType"].text]
            curve = f["curveType"].text if "curveType" in f else "A01"
            mrid = f["mRID"].text if "mRID" in f else ""
            for per in ts:
                if _local(per.tag) != "Period":
                    continue
                p = {_local(c.tag): c for c in per}
                ti = {_local(c.tag): c.text for c in p["timeInterval"]}
                start, end = pd.Timestamp(ti["start"]), pd.Timestamp(ti["end"])
                res = pd.Timedelta(
                    p["resolution"]
                    .text.replace("PT", "")
                    .lower()
                    .replace("m", "min")
                    .replace("h", "h")
                )
                slots = pd.date_range(start, end, freq=res, inclusive="left")
                pts = []
                for pt in per:
                    if _local(pt.tag) != "Point":
                        continue
                    q = {_local(c.tag): c.text for c in pt}
                    if "activation_Price.amount" in q:
                        pts.append(
                            (int(q["position"]), float(q["activation_Price.amount"]))
                        )
                pts.sort()
                if not pts:
                    continue
                if curve == "A03":
                    for i, (pos, val) in enumerate(pts):
                        nxt = pts[i + 1][0] if i + 1 < len(pts) else len(slots) + 1
                        for k in range(pos, nxt):
                            rows.append((slots[k - 1], val, direction, reserve, mrid))
                else:
                    for pos, val in pts:
                        rows.append((slots[pos - 1], val, direction, reserve, mrid))
    if not rows:
        raise NoMatchingDataError
    df = pd.DataFrame(
        rows, columns=["timestamp", "Price", "Direction", "ReserveType", "mRID"]
    ).set_index("timestamp")
    if not KEEP_MRID:
        df = df.drop(columns="mRID")
    df.index = pd.to_datetime(df.index, utc=True)
    return df.sort_index(kind="stable")


WEEK = pd.Timedelta(days=7)


def query_area(area, start, end, step=WEEK):
    parts = []
    lo = start
    while lo < end:
        hi = min(lo + step, end)
        try:
            d = parse(
                raw().query_activated_balancing_energy_prices(area, start=lo, end=hi)
            )
            parts.append(
                d[(d.index >= lo) & (d.index < hi)]
            )  # a Period crossing the window edge comes twice
        except NoMatchingDataError:
            pass
        lo = hi
    if not parts:
        raise NoMatchingDataError
    # several rows per key are kept, as entsoe-py does (several products; the loader averages them)
    return pd.concat(parts)


def query(cc, start, end):
    if cc != "DE":
        return query_area(cc, start, end)
    parts = []
    for a in DE_AREAS:
        try:
            parts.append(query_area(a, start, end))
        except NoMatchingDataError:
            pass
    if not parts:
        raise NoMatchingDataError
    df = pd.concat(parts).reset_index()
    return (
        df.groupby(["timestamp", "ReserveType", "Direction"], as_index=False)["Price"]
        .mean()
        .set_index("timestamp")
    )
