import sys
import unittest
from pathlib import Path

import pandas as pd
from entsoe.parsers import parse_activated_balancing_energy_prices

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from entsoe_balancing import parse

NS = "urn:iec62325.351:tc57wg16:451-6:balancingdocument:4:1"


def period(start, end, points):
    pts = "".join(
        f"<Point><position>{p}</position><activation_Price.amount>{v}</activation_Price.amount></Point>"
        for p, v in points
    )
    return (
        f"<Period><timeInterval><start>{start}</start><end>{end}</end></timeInterval>"
        f"<resolution>PT15M</resolution>{pts}</Period>"
    )


def document(*series):
    return (
        f'<?xml version="1.0" encoding="utf-8"?><Balancing_MarketDocument xmlns="{NS}">'
        + "".join(series)
        + "</Balancing_MarketDocument>"
    )


def timeseries(mrid, business, direction, curve, *periods):
    return (
        f"<TimeSeries><mRID>{mrid}</mRID><businessType>{business}</businessType>"
        f"<flowDirection.direction>{direction}</flowDirection.direction>"
        f"<curveType>{curve}</curveType>" + "".join(periods) + "</TimeSeries>"
    )


# MAVIR's layout since Oct 2026: one Period per block of quarter-hours with aFRR activation
HU_BLOCKS = document(
    timeseries(
        "1",
        "A96",
        "A02",
        "A03",
        period("2026-11-17T23:00Z", "2026-11-18T00:00Z", [(1, 10.0), (3, 12.0)]),
        period("2026-11-18T05:30Z", "2026-11-18T05:45Z", [(1, -5.0)]),
    ),
    timeseries(
        "2",
        "A96",
        "A01",
        "A03",
        period("2026-11-18T07:30Z", "2026-11-18T08:00Z", [(1, 200.0)]),
    ),
)


class BalancingParserTests(unittest.TestCase):
    def test_every_period_of_a_timeseries_is_read(self):
        df = parse(HU_BLOCKS)
        down = df[df.Direction == "Down"]["Price"]
        self.assertEqual(
            list(down.index),
            [
                pd.Timestamp("2026-11-17T23:00Z"),
                pd.Timestamp("2026-11-17T23:15Z"),
                pd.Timestamp("2026-11-17T23:30Z"),
                pd.Timestamp("2026-11-17T23:45Z"),
                pd.Timestamp("2026-11-18T05:30Z"),
            ],
        )
        # curve A03: a value holds until the next position, the last one until the end of its Period
        self.assertEqual(list(down), [10.0, 10.0, 12.0, 12.0, -5.0])
        up = df[df.Direction == "Up"]
        self.assertEqual(list(up["Price"]), [200.0, 200.0])
        self.assertEqual(set(df.ReserveType), {"aFRR"})

    def test_entsoe_py_loses_the_later_periods(self):
        # documents why the project does not use entsoe-py's parser for this category
        old = parse_activated_balancing_energy_prices(HU_BLOCKS)
        self.assertLess(len(old), len(parse(HU_BLOCKS)))

    def test_single_period_matches_entsoe_py(self):
        doc = document(
            timeseries(
                "1",
                "A96",
                "A01",
                "A03",
                period(
                    "2026-09-14T22:00Z", "2026-09-15T00:00Z", [(1, 50.0), (5, 60.0)]
                ),
            )
        )
        new = parse(doc)
        old = parse_activated_balancing_energy_prices(doc)
        self.assertEqual(list(new["Price"]), list(old["Price"]))
        self.assertEqual(list(new.index), list(pd.to_datetime(old.index, utc=True)))


if __name__ == "__main__":
    unittest.main()
